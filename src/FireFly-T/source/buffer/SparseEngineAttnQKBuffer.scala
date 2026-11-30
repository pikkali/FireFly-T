import spinal.core._
import MathUtils.mod
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps

case class SparseEngineAttnQKBufferCtrlInPort() extends Bundle {
  val fullTrackerDecr = Bool()
}

case class SparseEngineAttnQKBufferCtrlOutPort() extends Bundle {
  val nFull = Bool()
  val lastReduce = Bool()
  val lastFMap = Bool()
  val fullTrackerDecr = Bool()
}

case class SparseEngineAttnQKBuffer(fw: Int = 14, fh: Int = 14,
                                      mDim: Int = 8, kDim: Int = 32,
                                      tnDim: Int = 4, tmDim: Int = 4,
                                      gnDim: Int = 2, depth: Int) extends Component {

  require(((fw == 14 && fh == 14) || (fw == 8 && fh == 8)) &&
    mDim == 8 && kDim == 32 && tnDim == 4 && tmDim == 4 && gnDim == 2)

  val io = new Bundle {
    val push = Vec(slave(Flow(Vec(Vec(Bool(), tnDim), tmDim))), gnDim)
    val pop = master(Stream(Vec(Vec(Bool(), kDim), mDim)))
    val ctrlIn = in(SparseEngineAttnQKBufferCtrlInPort())
    val ctrlOut = out(SparseEngineAttnQKBufferCtrlOutPort())
  }

  noIoPrefix()



  val ram = Seq.fill(4)(SimpleDualPortRam(wordWidth = 64, wordCount = depth,
    wrMaskWidth = 8, wrMaskEnable = true, rdLatency = 2))

  val ptr = new Area{
    val doPop = Bool()
    val nEmpty = Bool()
    val push, basePush = Vec.fill(2)(RegInit(U(0, log2Up(depth) bits)))
    val pop, basePop = RegInit(U(0, log2Up(depth) bits))

    val write = new Area {
      // 14(hm)x2(wm)x7(hn)x2(hn)x2(wn)x4(t)x2(wm)x[2(wn)x4(wm)x4(wn)]
      val ramMask = Vec.fill(2)(RegInit(B(2 bits, 0 -> true, default -> false)))
      val byteMask = Vec.fill(2)(RegInit(B(8 bits, (1 downto 0) -> true, default -> false)))
      val s0Cnt = UpCounter(2, io.push.head.fire)   // 2(wm)
      val s1Cnt = UpCounter(4, s0Cnt.willOverflow)  // 4(t)
      val s2Cnt = UpCounter(2, s1Cnt.willOverflow)  // 2(wn)
      val s3Cnt = UpCounter(2, s2Cnt.willOverflow)  // 2(hn)
      val s4Cnt = UpCounter(if (fw == 14) 7 else 2, s3Cnt.willOverflow)  // 7(hn) or 2(hn)

      val s0Ovfl = Seq.tabulate(2)(p => Delay(s0Cnt.willOverflow, p, init = False))
      val s4Ovfl = Seq.tabulate(2)(p => Delay(s4Cnt.willOverflow, p, init = False))
      val s1OvflIfEna = Seq.tabulate(2)(p => Delay(s1Cnt.willOverflowIfEna, p))
      val s4OvflIfEna = Seq.tabulate(2)(p => Delay(s4Cnt.willOverflowIfEna, p))
      val s0s1OvflIfEna = Seq.tabulate(2)(p =>
        Delay(s0Cnt.willOverflowIfEna & s1Cnt.willOverflowIfEna, p))
      val s2s3OvflIfEna = Seq.tabulate(2)(p =>
        Delay(s2Cnt.willOverflowIfEna & s3Cnt.willOverflowIfEna, p))

      for (p <- io.push.indices) {
        when (io.push(p).fire) {
          ramMask(p) := ramMask(p).rotateLeft(1)
          when (s0s1OvflIfEna(p)) {
            byteMask(p) := byteMask(p).rotateLeft(2)
          }
        }
      }
    }

    val read = new Area {
      val s0Cnt = UpCounter(if (fw == 14) 7 else 2, doPop)  // 7(hn) or 2(hn)
      val s1Cnt = UpCounter(8, s0Cnt.willOverflow)  // 8(c)
      val s2Cnt = UpCounter(4, s1Cnt.willOverflow)  // 4(t)
      val s3Cnt = UpCounter(if (fw == 14) 2 else 1, s2Cnt.willOverflow)  // 2(wm) or 1(wm)
      val s4Cnt = UpCounter(fh, s3Cnt.willOverflow) // 14(hm) or 8(hm)
    }

    val arb = new Area {
      val ramDepth = log2Up(if (fw == 14) depth / 28 else depth / 8)
      val ptrDepth = log2Up(if (fw == 14) depth / 28 else depth / 8) + 1

      val empty = new Area {
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1) {
          incr := write.s4Ovfl.last
          decr := read.s2Cnt.willOverflow
          nEmpty := value.msb
        }
      }

      val full = new Area {
        val trackerIncr = Bool()
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) +
          (if (fw == 14) depth / 28 else depth / 8) - 1) {
          incr := trackerIncr
          decr := io.ctrlIn.fullTrackerDecr
          io.ctrlOut.nFull := value.msb
        }
      }
    }

    for (p <- io.push.indices) {
      when (write.s0Ovfl(p)) {
        push(p) := push(p) + U(if (fw == 14) 7 else 2)
        when (write.s1OvflIfEna(p)) {
          push(p) := basePush(p)
          when(write.s2s3OvflIfEna(p)) {
            push(p) := basePush(p) + 1
            basePush(p) := basePush(p) + 1
            when(write.s4OvflIfEna(p)) {
              push(p) := push(p) + 1
              basePush(p) := push(p) + 1
            }
          }
        }
      }
    }

    when (doPop) {
      pop := pop + 1
      when (read.s0Cnt.willOverflowIfEna & !read.s1Cnt.willOverflowIfEna) {
        pop := basePop
      }
    }
    when (read.s1Cnt.willOverflow) {
      basePop := pop + 1
    }
  }

  val push = new Area {
    val pushData = Seq.tabulate(4, 64) { (i, j) =>
      io.push(i % 2).payload((j / 4) % 4)(j % 4) }.map(_.asBits)

    (0 until 4).foreach { p =>
      ram(p).io.wr.addr := ptr.push(p % 2)
      ram(p).io.wr.data := pushData(p)
      ram(p).io.wr.en := io.push(p % 2).fire & ptr.write.ramMask(p % 2)(p / 2)
      ram(p).io.wr.mask := ptr.write.byteMask(p % 2)
    }
  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    ptr.doPop := addressGen.fire
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop

    val readArbitration = addressGen.m2sPipe()
    val s0s1s2OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna &
      ptr.read.s1Cnt.willOverflowIfEna & ptr.read.s2Cnt.willOverflowIfEna, addressGen.ready)
    val s0s1s2s3s4OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna &
      ptr.read.s1Cnt.willOverflowIfEna & ptr.read.s2Cnt.willOverflowIfEna &
      ptr.read.s3Cnt.willOverflowIfEna & ptr.read.s4Cnt.willOverflowIfEna, addressGen.ready)
    val s0OvflIfEnaReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna, addressGen.ready)
    ptr.arb.full.trackerIncr := s0s1s2OvflIfEnaReadArb & readArbitration.fire

    val ramPop = readArbitration.m2sPipe().translateWith(Vec(ram.map(_.io.rd.data)))
    ram.foreach { r =>
      r.io.rd.addr := addressGen.payload
      r.io.rd.en := addressGen.ready
      r.io.rd.dataEn := ramPop.isFree
    }

    val s0OvflIfEnaRamPop = RegNextWhen(s0OvflIfEnaReadArb, readArbitration.ready)
    val s0s1s2OvflIfEnaRamPop = RegNextWhen(s0s1s2OvflIfEnaReadArb, readArbitration.ready)
    val s0s1s2s3s4OvflIfEnaRamPop = RegNextWhen(s0s1s2s3s4OvflIfEnaReadArb, readArbitration.ready)

    val ramPopData = Vec(Seq.tabulate(8, 32) { (i, j) =>
      ramPop.payload((i / 4) * 2 + (j / 4) % 2)(((j / 4) / 2) * 16 + (i % 4) * 4 + j % 4) }.map(Vec(_)))

    (ramPop ~ ramPopData) >> io.pop
    io.ctrlOut.lastReduce := s0OvflIfEnaRamPop
    io.ctrlOut.lastFMap := s0s1s2s3s4OvflIfEnaRamPop
    io.ctrlOut.fullTrackerDecr := s0s1s2OvflIfEnaRamPop & io.pop.fire
  }
}
