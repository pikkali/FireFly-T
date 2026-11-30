import spinal.core._
import MathUtils.mod
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps

case class SparseEngineConvBufferCtrlInPort() extends Bundle {
  val fullTrackerDecr = Bool()
}

case class SparseEngineConvBufferCtrlOutPort() extends Bundle {
  val nFull = Bool()
}

case class SparseEngineConvBuffer(pPx: Int = 2, pTs: Int = 4, pCi: Int = 16,
                                    rpCo: Int = 4, rtCo: Int = 16, depth: Int) extends Component {

  require(pTs == 4 && pPx == 2 && pCi == 16 && rpCo == 4 && rtCo == 16)

  val io = new Bundle {
    val push = slave(Flow(Vec(Vec(Bits(rpCo bits), pTs), pPx)))
    val pop = master(Stream(Fragment(Vec(Vec(Bits(pCi bits), pTs), pPx))))
    val ctrlIn = in(SparseEngineConvBufferCtrlInPort())
    val ctrlOut = out(SparseEngineConvBufferCtrlOutPort())
  }

  noIoPrefix()



  val ram = Seq.fill(pTs)(SimpleDualPortRam(wordWidth = 32, wordCount = depth,
    wrMaskWidth = 4, wrMaskEnable = true, rdLatency = 2))

  val ptr = new Area{
    val doPush, doPop = Bool()
    val nEmpty = Bool()
    val push = (0 until 2).map(p => RegInit(U(p * 2, log2Up(depth) bits)))
    val pop = RegInit(U(0, log2Up(depth) bits))

    val write = new Area {
      doPush := RegNext(io.push.fire, False)
      // 7(w)x2(c)x4(c)x2(c)x[2(w)x4(t)x4(c)]
      val ramMask = RegInit(B(4 bits, (1 downto 0) -> true, default -> false))
      val byteMask = RegInit(B(4 bits, (1 downto 0) -> true, default -> false))
      val s0Cnt = UpCounter(2, io.push.fire)        // 2(c)
      val s1Cnt = UpCounter(4, s0Cnt.willOverflow)  // 4(c)
      val s2Cnt = UpCounter(2, s1Cnt.willOverflow)  // 2(c)

      val s0Ovfl = RegNext(s0Cnt.willOverflow, False)
      val s0OvflIfEna = RegNext(s0Cnt.willOverflowIfEna)
      val s1OvflIfEna = RegNext(s1Cnt.willOverflowIfEna)
      val s2OvflIfEna = RegNext(s2Cnt.willOverflowIfEna)

      when (doPush) {
        byteMask := byteMask.rotateLeft(2)
        when (s0OvflIfEna) {
          ramMask := ramMask.rotateLeft(1)
        }
      }
    }

    val read = new Area {
      val s0Cnt = UpCounter(2, doPop)               // 2(c)
      val s1Cnt = UpCounter(2, s0Cnt.willOverflow)  // 2(w)
    }

    val arb = new Area {
      val ramDepth = log2Up(depth / 4)
      val ptrDepth = log2Up(depth / 4) + 1

      val empty = new Area {
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1) {
          incr := write.s2Cnt.willOverflow
          decr := read.s1Cnt.willOverflow
          nEmpty := value.msb
        }
      }

      val full = new Area {
        val trackerIncr = Bool()
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) + (depth / 4) - 1) {
          incr := trackerIncr
          decr := io.ctrlIn.fullTrackerDecr
          io.ctrlOut.nFull := value.msb
        }
      }
    }

    for (p <- 0 until 2) {
      when (write.s0Ovfl) {
        push(p) := push((p + 1) % 2)
        when (write.s1OvflIfEna) {
          push(p) := push((p + 1) % 2) + 1
          when (write.s2OvflIfEna) {
            push(p) := push((p + 1) % 2) + 3
          }
        }
      }
    }

    when (doPop) {
      pop := pop + 1
    }
  }

  val push = new Area {
    // [2(w)x4(c)]x[2(w)x4(c)]
    val pushData = RegNext(Vec(Seq.tabulate(32, 4) { (j, i) =>
        io.push.payload(i % 2)((j % 16) / 4)(j % 4) }.map(_.grouped(2).toSeq.
      flatMap(_.asBits.rotateLeft(ptr.write.s1Cnt.lsb.asUInt).asBools)).transpose.map(_.asBits)))

    (0 until 4).foreach { p =>
      ram(p).io.wr.addr := ptr.push(p % 2)
      ram(p).io.wr.data := pushData(p)
      ram(p).io.wr.en := ptr.doPush & ptr.write.ramMask(p)
      ram(p).io.wr.mask := ptr.write.byteMask
    }
  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    ptr.doPop := addressGen.fire
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop

    val readArbitration = addressGen.m2sPipe()
    val s0s1OvflIfEna = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna &
      ptr.read.s1Cnt.willOverflowIfEna, addressGen.ready)
    ptr.arb.full.trackerIncr := readArbitration.fire & s0s1OvflIfEna

    val ramPop = readArbitration.m2sPipe().translateWith(Vec(ram.map(_.io.rd.data)))
    ram.foreach { r =>
      r.io.rd.addr := addressGen.payload
      r.io.rd.en := addressGen.ready
      r.io.rd.dataEn := ramPop.isFree
    }
    val s1ValueReadArb = RegNextWhen(ptr.read.s1Cnt.value, addressGen.ready)
    val s1ValueRamPop = RegNextWhen(s1ValueReadArb, readArbitration.ready)
    val lastReadArb = RegNextWhen(ptr.read.s0Cnt.willOverflowIfEna, addressGen.ready)
    val lastRamPop = RegNextWhen(lastReadArb, readArbitration.ready)

    val ramPopRotate = ramPop.payload.map(_.asBools).transpose.
      map(_.asBits.rotateRight(s1ValueRamPop).asBools).transpose
    val ramPopData = Vec(Seq.tabulate(pPx, pTs, pCi) { (px, pt, pc) =>
      ramPopRotate(px * 2 + pc / 8)(((pc % 8) / 4) * 16 + pt * 4 + pc % 4)
    }.map(x => Vec(x.map(_.asBits))))

    io.pop << (ramPop ~ ramPopData).m2sPipe().
      addFragmentLast(RegNextWhen(lastRamPop, ramPop.ready))
  }
}
