import spinal.core._
import MathUtils.mod
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps

case class SparseEngineAttnQBufferCtrlInPort() extends Bundle {
  val fullTrackerDecr = Bool()
}

case class SparseEngineAttnQBufferCtrlOutPort() extends Bundle {
  val nFull = Bool()
  val lastReduce = Bool()
  val lastFMap = Bool()
  val fullTrackerDecr = Bool()
}

case class SparseEngineAttnQBuffer(pTs: Int = 4, pPx: Int = 2, fw: Int = 14, fh: Int = 14,
                                     pDim: Int = 1, nDim: Int = 8, kDim: Int = 32,
                                     rpCo: Int = 4, rtCo: Int = 16, depth: Int) extends Component {

  require(pTs == 4 && pPx == 2 && ((fw == 14 && fh == 14) || (fw == 8 && fh == 8)) &&
    pDim == 1 && nDim == 8 && kDim == 32 && rpCo == 4 && rtCo == 16)

  val io = new Bundle {
    val push = slave(Flow(Vec(Vec(Bits(rpCo bits), pTs), pPx)))
    val pop = master(Stream(Vec(Vec(Bool(), kDim), nDim)))
    val ctrlIn = in(SparseEngineAttnQBufferCtrlInPort())
    val ctrlOut = out(SparseEngineAttnQBufferCtrlOutPort())
  }

  noIoPrefix()



  val ram = Seq.fill(pTs)(SimpleDualPortRam(wordWidth = 64, wordCount = depth,
    wrMaskWidth = 8, wrMaskEnable = true, rdLatency = 2))

  val ptr = new Area{
    val doPush, doPop = Bool()
    val nEmpty = Bool()
    val basePop, pop = RegInit(U(0, log2Up(depth) bits))
    val basePush, push = Seq.tabulate(pTs)(pt => RegInit(U(pt * (rpCo * rtCo / kDim), log2Up(depth) bits)))

    val write = new Area {
      // 2(w)x16(c)x[2(w)x4(c)] = 2(w)x2(c)x2(c)x4(c)x[2(w)x4(c)]
      val writeMask = RegInit(B(8 bits, 0 -> true, default -> false))
      val s0Cnt = UpCounter(4, io.push.fire)                  // 4(c)
      val s1Cnt = UpCounter(2, s0Cnt.willOverflow)            // 2(c)
      val s2Cnt = UpCounter(2, s1Cnt.willOverflow)            // 2(c)
      val s3Cnt = DynBndUpCounter(2, s2Cnt.willOverflow)      // 2(w)
      val s4Cnt = UpCounter(2, s3Cnt.willOverflow)            // 2(w)
      val s5Cnt = UpCounter(if (fw == 14) 2 else 1, s4Cnt.willOverflow) // 2(w) or 1(w)
      if (fw == 14) {
        // 000 -> 1, 001 -> 1, 010 -> 1, 011 -> 1, 100 -> 1, 101 -> 1, 110 -> 0
        s3Cnt.willShift := s3Cnt.willOverflowIfEna
        s3Cnt.setBound(Mux(s5Cnt.msb & !s4Cnt.msb, U(0), U(1)))
      } else {
        s3Cnt.willShift := False
      }

      val s0s1s2OvflIfEna = RegNext(s0Cnt.willOverflowIfEna & s1Cnt.willOverflowIfEna & s2Cnt.willOverflowIfEna)
      val s2s3OvflIfEna = RegNext(s2Cnt.willOverflowIfEna & s3Cnt.willOverflowIfEna)
      val s1OvflIfEna = RegNext(s1Cnt.willOverflowIfEna)
      val s3OvflIfEna = RegNext(s3Cnt.willOverflowIfEna)
      val s4OvflIfEna = RegNext(s4Cnt.willOverflowIfEna)
      val s0Ovfl = RegNext(s0Cnt.willOverflow, False)
      val s4Ovfl = RegNext(s4Cnt.willOverflow, False)

      when (doPush) {
        writeMask.subdivideIn(64 / (pPx * pTs * rpCo) slices).foreach(m => m := m.rotateLeft(1))
        when (s0s1s2OvflIfEna) {
          writeMask := writeMask.rotateLeft(1)
          when (s3OvflIfEna) {
            writeMask := B(8 bits, 0 -> true, default -> false)
          }
        }
      }
    }

    val read = new Area {
      val s0Cnt = UpCounter(2, doPop)                    // 2(c)
      val s1Cnt = UpCounter(4, s0Cnt.willOverflow)       // 4(t)
      val s2Cnt = UpCounter(if (fw == 14) 2 else 1, s1Cnt.willOverflow)  // 2(wk) or 1(wk)
      val s3Cnt = UpCounter(fh, s2Cnt.willOverflow)      // 14(hk) or 8(hk)
      val s4Cnt = UpCounter(if (fw == 14) 2 else 1, s3Cnt.willOverflow)  // 2(wq) or 1(wq)
      val s5Cnt = UpCounter(fh, s4Cnt.willOverflow)      // 14(hq) or 8(hq)
    }

    val arb = new Area {
      val empty = new Area {
        val ramDepth = log2Up(depth / 8)
        val ptrDepth = log2Up(depth / 8) + 1

        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1) {
          incr := write.s4Ovfl
          decr := read.s3Cnt.willOverflow
          nEmpty := value.msb
        }
      }

      val full = new Area {
        val ramDepth = log2Up(depth / 16)
        val ptrDepth = log2Up(depth / 16) + 1

        val trackerIncr = Bool()
        val trackerDecr = io.ctrlIn.fullTrackerDecr
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) + (depth / 16) - 1) {
          incr := trackerIncr
          decr := trackerDecr
          io.ctrlOut.nFull := value.msb
        }
      }
    }

    for (pt <- 0 until pTs) {
      when (write.s0Ovfl) {
        push(pt) := push(mod(pt - 1, pTs))
        when (write.s1OvflIfEna) {
          push(pt) := basePush(pt) + write.s2Cnt.valueNext
          when (write.s2s3OvflIfEna) {
            push(pt) := basePush(mod(pt - 2, pTs))
            basePush(pt) := basePush(mod(pt - 2, pTs))
            when (write.s4OvflIfEna) {
              push(pt) := basePush(mod(pt - 2, pTs)) + U(pTs * (rpCo * rtCo / kDim))
              basePush(pt) := basePush(mod(pt - 2, pTs)) + U(pTs * (rpCo * rtCo / kDim))
            }
          }
        }
      }
    }

    when (doPop) {
      pop := pop + 1
      when (read.s0Cnt.willOverflowIfEna & read.s1Cnt.willOverflowIfEna &
      !(read.s2Cnt.willOverflowIfEna & read.s3Cnt.willOverflow)) {
        pop := basePop
      }
    }

    when (read.s3Cnt.willOverflow) {
      basePop := pop + 1
    }
  }

  val push = new Area {
    // [2(w)x4(c)]x[2(w)x4(c)]
    val pushData = Vec(Seq.tabulate(64, pTs) { (pxpc, pt) =>
        io.push.payload((pxpc / rpCo) % pPx)(pt)(pxpc % rpCo) }.
      map(_.asBits.rotateLeft((ptr.write.s4Cnt << 1) + ptr.write.s1Cnt).asBools).transpose.map(_.asBits))
    val pushShift = io.push.translateWith(pushData).m2sPipe()
    ptr.doPush := pushShift.fire

    (0 until pTs).foreach { pt =>
      ram(pt).io.wr.addr := ptr.push(pt)
      ram(pt).io.wr.data := pushShift.payload(pt)
      ram(pt).io.wr.en := pushShift.fire
      ram(pt).io.wr.mask := ptr.write.writeMask
    }
  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    ptr.doPop := addressGen.fire
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop

    val readArbitration = addressGen.m2sPipe()
    val s0s1s2s3s4OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna & ptr.read.s1Cnt.willOverflowIfEna &
      ptr.read.s2Cnt.willOverflowIfEna & ptr.read.s3Cnt.willOverflowIfEna & ptr.read.s4Cnt.willOverflowIfEna, addressGen.ready)
    val s0s1s2s3OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna & ptr.read.s1Cnt.willOverflowIfEna &
      ptr.read.s2Cnt.willOverflowIfEna & ptr.read.s3Cnt.willOverflowIfEna, addressGen.ready)
    val s0OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna, addressGen.ready)
    val s4OvflIfEnaReadArb = RegNextWhen(ptr.read.s4Cnt.willOverflowIfEna, addressGen.ready)
    val s5OvflIfEnaReadArb = RegNextWhen(ptr.read.s5Cnt.willOverflowIfEna, addressGen.ready)
    val s1CntReadArb = RegNextWhen(ptr.read.s1Cnt.value, addressGen.ready)
    ptr.arb.full.trackerIncr := s0s1s2s3s4OvflIfEnaReadArb & readArbitration.fire

    val ramPop = readArbitration.m2sPipe().translateWith(Vec(ram.map(_.io.rd.data)))
    ram.foreach { r =>
      r.io.rd.addr := addressGen.payload
      r.io.rd.en := addressGen.ready
      r.io.rd.dataEn := ramPop.isFree
    }

    val s1CntRamPop = RegNextWhen(s1CntReadArb, readArbitration.ready)
    val s0s1s2s3OvflIfEnaRamPop = RegNextWhen(s0s1s2s3OvflIfEnaReadArb, readArbitration.ready)
    val s0OvflIfEnaRamPop = RegNextWhen(s0OvflIfEnaReadArb, readArbitration.ready)
    val s4OvflIfEnaRamPop = RegNextWhen(s4OvflIfEnaReadArb, readArbitration.ready)
    val s0s1s2s3s4s5OvflIfEnaRamPop = RegNextWhen(s0s1s2s3s4OvflIfEnaReadArb & s5OvflIfEnaReadArb, readArbitration.ready)
    val ramPopRotate = ramPop.payload.map(_.asBools).
      transpose.map(_.asBits.rotateRight(s1CntRamPop).asBools).transpose
    val ramPopData = Vec(Seq.tabulate(8, 32) { (w, c) =>
      val data = ramPopRotate((w / 4) * 2 + c / 16)((w % 4) / 2 * 32 + (w % 2) * 4 + (c % 16) / 4 * 8 + c % 4)
      if (fw == 14 && (w == 6 || w == 7)) Mux(s4OvflIfEnaRamPop, False, data) else data
    }.map(Vec(_)))

    (ramPop ~ ramPopData).m2sPipe() >> io.pop
    io.ctrlOut.lastReduce := RegNextWhen(s0OvflIfEnaRamPop, ramPop.ready)
    io.ctrlOut.lastFMap := RegNextWhen(s0s1s2s3s4s5OvflIfEnaRamPop, ramPop.ready)
    io.ctrlOut.fullTrackerDecr := RegNextWhen(s0s1s2s3OvflIfEnaRamPop, ramPop.ready) & io.pop.fire
  }
}
