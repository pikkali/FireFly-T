import spinal.core._
import MathUtils.mod
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps

case class SparseEngineAttnQKVBufferCtrlInPort() extends Bundle {
  val fullTrackerDecr = Bool()
}

case class SparseEngineAttnQKVBufferCtrlOutPort() extends Bundle {
  val nFull = Bool()
}

case class SparseEngineAttnQKVBuffer(pPx: Int = 2, pTs: Int = 4, pCi: Int = 16,
                                     fw: Int = 14, fh: Int = 14, tnDim: Int = 4,
                                     tmDim: Int = 4, gnDim: Int = 2, depth: Int) extends Component {

  require(pPx == 2 && pTs == 4 && pCi == 16 &&
    ((fw == 14 && fh == 14) || (fw == 8 && fh == 8)) &&
    tnDim == 4 && tmDim == 4 && gnDim == 2)

  val io = new Bundle {
    val push = Vec(slave(Flow(Vec(Vec(Bool(), tnDim), tmDim))), gnDim)
    val pop = master(Stream(Fragment(Vec(Vec(Bits(pCi bits), pTs), pPx))))
    val ctrlIn = in(SparseEngineAttnQKVBufferCtrlInPort())
    val ctrlOut = out(SparseEngineAttnQKVBufferCtrlOutPort())
  }

  noIoPrefix()



  val ram = Seq.fill(4)(SimpleDualPortRam(wordWidth = 32, wordCount = depth,
    wrMaskWidth = 4, wrMaskEnable = true, rdLatency = 2))

  val buf = new Area {
    val fifo = (0 until gnDim).map(gn => StreamFifo(
      Vec(Vec(Bool(), tnDim), tmDim), depth = gnDim + (gnDim - gn), forFMax = true))
    for (gn <- 0 until gnDim) {
      fifo(gn).io.push.valid := io.push(gn).valid
      fifo(gn).io.push.payload := io.push(gn).payload
      fifo(gn).io.pop.ready := fifo.zipWithIndex.collect {
        case (f, i) if i != gn => f.io.pop.valid }.andR
    }
    val pop = Flow(Vec(Vec(Bool(), tnDim * gnDim), tmDim))
    pop.valid := fifo.map(_.io.pop.valid).andR
    pop.payload := Vec(fifo.map(_.io.pop.payload).transpose.map(x => Vec(x.flatten)))
  }

  val ptr = new Area {
    val doPop, doPush = Bool()
    val nEmpty = Bool()
    val push, basePush = (0 until 4).map(p => RegInit(U(p * 2, log2Up(depth) bits)))
    val pop, basePop = RegInit(U(0, log2Up(depth) bits))

    val write = new Area {
      doPush := RegNext(buf.pop.fire, False)
      // 14(h)x2(w)x2(t)x2(t)x2(c)x2(c)x2(c)x2(w)x[4(w)x8(c)]
      val byteMask = RegInit(B(4 bits, 0 -> true, default -> false))
      val s0Cnt = UpCounter(2, buf.pop.fire)        // 2(w)
      val s1Cnt = UpCounter(2, s0Cnt.willOverflow)  // 2(c)
      val s2Cnt = UpCounter(2, s1Cnt.willOverflow)  // 2(c)
      val s3Cnt = UpCounter(2, s2Cnt.willOverflow)  // 2(c)
      val s4Cnt = UpCounter(2, s3Cnt.willOverflow)  // 2(t)
      val s5Cnt = UpCounter(2, s4Cnt.willOverflow)  // 2(t)

      val s3ValueNext = RegNext(s3Cnt.valueNext)
      val s5Ovfl = RegNext(s5Cnt.willOverflow, False)
      val s0OvflIfEna = RegNext(s0Cnt.willOverflowIfEna)
      val s1OvflIfEna = RegNext(s1Cnt.willOverflowIfEna)
      val s5OvflIfEna = RegNext(s5Cnt.willOverflowIfEna)
      val s1s2s3OvflIfEna = RegNext(s1Cnt.willOverflowIfEna &
        s2Cnt.willOverflowIfEna & s3Cnt.willOverflowIfEna)
      val s2s3s4OvflIfEna = RegNext(s2Cnt.willOverflowIfEna &
        s3Cnt.willOverflowIfEna & s4Cnt.willOverflowIfEna)

      when (doPush) {
        when (s0OvflIfEna) {
          byteMask.subdivideIn(2 slices).foreach(m => m := m.rotateLeft(1))
          when (s1s2s3OvflIfEna) {
            byteMask := byteMask.rotateLeft(1)
          }
        }
      }
    }

    val read = new Area {
      val s0Cnt = UpCounter(2, doPop)                     // 2(c)=64(c)/(16(c)x2(c))=pCo/(pCixpPx)
      val s1Cnt = DynBndUpCounter(8, s0Cnt.willOverflow)  // 8(w)
      val s2Cnt = UpCounter(2, s1Cnt.willOverflow)        // 2(w) or 2(h)
      val s3Cnt = UpCounter(if (fw == 14) 14 else 4, s2Cnt.willOverflow) // 14(h) or 4(h)
      if (fw == 14) {
        s1Cnt.willShift := s1Cnt.willOverflowIfEna
        s1Cnt.setBound(Mux(s2Cnt.willOverflowIfEna, U(8 - 1), U(6 - 1)))
      } else {
        s1Cnt.willShift := False
      }
    }

    val arb = new Area {
      val ramDepth = log2Up(depth / 16)
      val ptrDepth = log2Up(depth / 16) + 1

      val empty = new Area {
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1) {
          incr := write.s5Ovfl
          decr := read.s1Cnt.willOverflow
          nEmpty := value.msb
        }
      }

      val full = new Area {
        val trackerIncr = Bool()
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) + (depth / 16) - 1) {
          incr := trackerIncr
          decr := io.ctrlIn.fullTrackerDecr
          io.ctrlOut.nFull := value.msb
        }
      }
    }

    for (i <- 0 until 4) {
      when (doPush) {
        push(i) := push(i) + 8 // 2 * 4
        when (write.s0OvflIfEna) {
          push(i) := basePush(i) + write.s3ValueNext
          when (write.s1OvflIfEna) {
            push(i) := basePush((i + 2) % 4) + write.s3ValueNext
            basePush(i) := basePush((i + 2) % 4)
            when (write.s2s3s4OvflIfEna) {
              push(i) := basePush((i + 1) % 4) + write.s3ValueNext
              basePush(i) := basePush((i + 1) % 4)
              when (write.s5OvflIfEna) {
                push(i) := basePush((i + 3) % 4) + 16
                basePush(i) := basePush((i + 3) % 4) + 16
              }
            }
          }
        }
      }
    }

    when (doPop) {
      pop := pop + 1
      if (fw == 14) {
        when (read.s0Cnt.willOverflowIfEna & read.s1Cnt.willOverflowIfEna &
          read.s2Cnt.willOverflowIfEna) {
          pop := pop + 5
        }
      }
    }
  }

  val push = new Area {
    // 2(t)x2(c)x8(c)
    val pushData = RegNext(Vec(Seq.tabulate(32, 4) {
        (j, i) => buf.pop.payload(i)(j % 8) }.map(_.asBits.rotateLeft(
        (ptr.write.s2Cnt.value ## ptr.write.s5Cnt.value).asUInt).asBools).
      transpose.map(_.asBits)))

    (0 until 4).foreach { p =>
      ram(p).io.wr.addr := ptr.push(p)
      ram(p).io.wr.data := pushData(p)
      ram(p).io.wr.en := ptr.doPush
      ram(p).io.wr.mask := ptr.write.byteMask
    }
  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    ptr.doPop := addressGen.fire
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop

    val readArbitration = addressGen.m2sPipe()
    val s1CntDropMsbReadArb = RegNextWhen(ptr.read.s1Cnt.value.dropHigh(1).asUInt, addressGen.ready)
    val s0OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna, addressGen.ready)
    val s0s1OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna &
      ptr.read.s1Cnt.willOverflowIfEna, addressGen.ready)
    ptr.arb.full.trackerIncr := s0s1OvflIfEnaReadArb & readArbitration.fire

    val ramPop = readArbitration.m2sPipe().translateWith(Vec(ram.map(_.io.rd.data)))
    ram.foreach { r =>
      r.io.rd.addr := addressGen.payload
      r.io.rd.en := addressGen.ready
      r.io.rd.dataEn := ramPop.isFree
    }
    val s1CntDropMsbRamPop = RegNextWhen(s1CntDropMsbReadArb, readArbitration.ready)
    val s0OvflIfEnaRamPop = RegNextWhen(s0OvflIfEnaReadArb, readArbitration.ready)
    val ramPopData = cloneOf(io.pop.fragment)
    ramPopData.assignFromBits(ramPop.payload.map(_.asBools).transpose.map(_.asBits.
      rotateRight(s1CntDropMsbRamPop).asBools).transpose.map(Vec(_)).asBits)

    io.pop << (ramPop ~ ramPopData).m2sPipe().addFragmentLast(
      RegNextWhen(s0OvflIfEnaRamPop, ramPop.ready, False))
  }
}
