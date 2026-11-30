import spinal.core._
import MathUtils.mod
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps

case class SparseEngineAttnVBufferCtrlInPort() extends Bundle {
  val fullTrackerDecr = Bool()
}

case class SparseEngineAttnVBufferCtrlOutPort() extends Bundle {
  val nFull = Bool()
}

case class SparseEngineAttnVBuffer(pTs: Int = 4, pPx: Int = 2, fw: Int = 14, fh: Int = 14,
                                     pDim: Int = 1, nDim: Int = 8, kDim: Int = 32,
                                     rpCo: Int = 4, rtCo: Int = 16, depth: Int) extends Component {

  require(pTs == 4 && pPx == 2 && ((fw == 14 && fh == 14) || (fw == 8 && fh == 8)) &&
    pDim == 1 && nDim == 8 && kDim == 32 && rpCo == 4 && rtCo == 16)

  val io = new Bundle {
    val push = slave(Flow(Vec(Vec(Bits(rpCo bits), pTs), pPx)))
    val pop = master(Stream(Vec(Vec(Bool(), kDim), nDim)))
    val ctrlIn = in(SparseEngineAttnVBufferCtrlInPort())
    val ctrlOut = out(SparseEngineAttnVBufferCtrlOutPort())
  }

  noIoPrefix()



  val ram = Seq.fill(pTs)(SimpleDualPortRam(wordWidth = if (fw == 14) 56 else 64, wordCount = depth,
    wrMaskWidth = if (fw == 14) 7 else 8, wrMaskEnable = true, rdLatency = 2))

  val ptr = new Area{
    val doPush, doPop = Bool()
    val nEmpty = Bool()
    val basePop, offsetPop, pop = RegInit(U(0, log2Up(depth) bits))
    val basePush, push = Seq.tabulate(pTs)(pt => RegInit(U(pt * 8, log2Up(depth) bits)))

    val write = new Area {
      // 2(h)x14(w)x64(c) = 2(h)x7(w)x8(c)x2(c)x[2(w)x4(c)]
      val writeMask = RegInit(B((if (fw == 14) 7 else 8) bits, 0 -> true, default -> false))
      val s0Cnt = UpCounter(2, io.push.fire)             // 2(c)
      val s1Cnt = UpCounter(8, s0Cnt.willOverflow)       // 8(c)
      val s2Cnt = UpCounter(if (fw == 14) 7 else 8, s1Cnt.willOverflow) // 7(w) or 8(w)=4(w)x2(h)
      val s3Cnt = UpCounter(2, s2Cnt.willOverflow)       // 2(h)

      val s1s2OvflIfEna = RegNext(s1Cnt.willOverflowIfEna & s2Cnt.willOverflowIfEna)
      val s0OvflIfEna = RegNext(s0Cnt.willOverflowIfEna)
      val s3OvflIfEna = RegNext(s3Cnt.willOverflowIfEna)
      val s1Ovfl = RegNext(s1Cnt.willOverflow, False)
      val s3Ovfl = RegNext(s3Cnt.willOverflow, False)

      when (s1Ovfl) {
        writeMask := writeMask.rotateLeft(1)
      }
    }

    val read = new Area {
      val s0Cnt = UpCounter(if (fw == 14) 7 else 2, doPop)  // 7(hv) or 2(hv)
      val s1Cnt = UpCounter(8, s0Cnt.willOverflow)  // 8(c)
      val s2Cnt = UpCounter(4, s1Cnt.willOverflow)  // 4(t)
      val s3Cnt = UpCounter(if (fw == 14) 2 else 1, s2Cnt.willOverflow)  // 2(wq) or 1(wq)
      val s4Cnt = UpCounter(fh, s3Cnt.willOverflow) // 14(hq) or 8(hq)
    }

    val arb = new Area {
      val ramDepth = log2Up(depth / 32)
      val ptrDepth = log2Up(depth / 32) + 1

      val empty = new Area {
        val trace = RegInit(False)
          .setWhen(read.s0Cnt.willOverflow & !(read.s1Cnt.willOverflowIfEna &
            read.s2Cnt.willOverflowIfEna & read.s3Cnt.willOverflowIfEna & read.s4Cnt.willOverflowIfEna))
          .clearWhen(read.s4Cnt.willOverflow)
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1) {
          incr := write.s3Ovfl
          decr := doPop & ((read.s0Cnt.willOverflowIfEna & read.s1Cnt.willOverflowIfEna &
            read.s2Cnt.willOverflowIfEna & read.s3Cnt.willOverflowIfEna & read.s4Cnt.willOverflowIfEna) |
            (!trace & !(read.s0Cnt.willOverflow & !(read.s1Cnt.willOverflowIfEna &
              read.s2Cnt.willOverflowIfEna & read.s3Cnt.willOverflowIfEna & read.s4Cnt.willOverflowIfEna))))
          nEmpty := value.msb
        }
      }

      val full = new Area {
        val s0Cnt = UpCounter(if (fw == 14) 2 else 4, io.ctrlIn.fullTrackerDecr) // 2(h) or 4(h)
        val trackerIncr = Bool()
        val trackerDecr = s0Cnt.willOverflow

        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) + (depth / 32) - 1) {
          incr := trackerIncr
          decr := trackerDecr
          io.ctrlOut.nFull := value.msb
        }
      }
    }

    for (pt <- 0 until pTs) {
      when (doPush) {
        push(pt) := push(mod(pt - 2, pTs))
        when (write.s0OvflIfEna) {
          push(pt) := basePush(pt) + write.s1Cnt.valueNext
          when (write.s1s2OvflIfEna) {
            push(pt) := basePush(mod(pt - 1, pTs))
            basePush(pt) := basePush(mod(pt - 1, pTs))
            when (write.s3OvflIfEna) {
              push(pt) := basePush(mod(pt + 1, pTs)) + U(pTs * 8)
              basePush(pt) := basePush(mod(pt + 1, pTs)) + U(pTs * 8)
            }
          }
        }
      }
    }

    when (doPop) {
      pop := pop + 32 // pTs * tWr
      when (read.s0Cnt.willOverflowIfEna) {
        pop := offsetPop + 1
        offsetPop := offsetPop + 1
        when (read.s1Cnt.willOverflowIfEna & read.s2Cnt.willOverflowIfEna) {
          pop := basePop
          offsetPop := basePop
          when (read.s3Cnt.willOverflowIfEna & read.s4Cnt.willOverflowIfEna) {
            pop := pop + 1
            basePop := pop + 1
            offsetPop := pop + 1
          }
        }
      }
    }
  }

  val push = new Area {
    // [2(w)x4(c)]x[2(w)x4(c)]
    val pushData = Vec(Seq.tabulate(if (fw == 14) 56 else 64, pTs) {
        (pxpc, pt) => io.push.payload((pxpc / rpCo) % pPx)(pt)(pxpc % rpCo) }.
      map(_.asBits.rotateLeft((ptr.write.s0Cnt << 1) + ptr.write.s3Cnt).asBools).transpose.map(_.asBits))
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
    val s1s2s3s4CntOvflIfEna = RegNextWhen(ptr.read.s1Cnt.willOverflowIfEna & ptr.read.s2Cnt.willOverflowIfEna &
      ptr.read.s3Cnt.willOverflowIfEna & ptr.read.s4Cnt.willOverflowIfEna, addressGen.ready)
    val s2CntReadArb = RegNextWhen(ptr.read.s2Cnt.value, addressGen.ready)
    ptr.arb.full.trackerIncr := s1s2s3s4CntOvflIfEna & readArbitration.fire

    val ramPop = readArbitration.m2sPipe().translateWith(Vec(ram.map(_.io.rd.data)))
    ram.foreach { r =>
      r.io.rd.addr := addressGen.payload
      r.io.rd.en := addressGen.ready
      r.io.rd.dataEn := ramPop.isFree
    }
    val s2CntRamPop = RegNextWhen(s2CntReadArb, readArbitration.ready)
    val ramPopRotate = ramPop.payload.map(_.asBools).
      transpose.map(_.asBits.rotateRight(s2CntRamPop).asBools).transpose
    val ramPopData = Vec(Seq.tabulate(8, 32) { (c, w) =>
      if ((fw == 14) && (w % 16 == 14 || w % 16 == 15)) False
      else ramPopRotate((c / 4) * 2 + w / 16)((w % 2) * 4 + (w % 16) / 2 * 8 + c % 4)
    }.map(Vec(_)))

    (ramPop ~ ramPopData).m2sPipe() >> io.pop
  }
}
