import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.util.Random
import scala.language.postfixOps


case class SparseEngineResOutBufferCtrlInPort() extends Bundle {
  val fullTrackerDecr = Bool()
}

case class SparseEngineResOutBufferCtrlOutPort() extends Bundle {
  val nFull = Bool()
}

case class SparseEngineResOutBuffer(axiDataWidth: Int, residualWidth: Int,
                                    resFh: Int, resFw: Int, pPx: Int, pTs: Int,
                                    pWr: Int, tWr: Int, depth: Int) extends Component {

  require(axiDataWidth == pPx * pTs * pWr * residualWidth)

  val io = new Bundle {
    val push = slave(Flow(Vec(Vec(SInt(residualWidth bits), pWr), pPx * pTs)))
    val pop = master(Axi4Stream(Axi4StreamConfig(
      dataWidth = axiDataWidth / 8, useKeep = true, useLast = true)))
    val ctrlIn = in(SparseEngineResOutBufferCtrlInPort())
    val ctrlOut = out(SparseEngineResOutBufferCtrlOutPort())
  }

  noIoPrefix()


  val ram = Mem(Vec(Vec(SInt(residualWidth bits), pWr), pPx * pTs), depth)

  val ptr = new Area {
    val doPush, doPop = Bool()
    val nEmpty = Bool()
    val push, pop = RegInit(U(0, log2Up(depth) bits))

    val arb = new Area {
      val ramDepth = log2Up(depth / tWr)
      val ptrDepth = log2Up(depth / tWr) + 1

      val empty = new Area {
        val incrCond, decrCond = Bool()
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1) {
          incr := incrCond
          decr := decrCond
          nEmpty := value.msb
        }
      }

      val full = new Area {
        val incrCond, decrCond = Bool()
        val tracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) + (depth / tWr) - 1) {
          incr := incrCond
          decr := decrCond
          io.ctrlOut.nFull := value.msb
        }
      }
    }
  }

  val push = new Area {
    ptr.doPush := io.push.fire

    val rtCnt = UpCounter(tWr, ptr.doPush)
    ptr.arb.empty.incrCond := rtCnt.willOverflow
    ptr.arb.full.decrCond := io.ctrlIn.fullTrackerDecr

    when (ptr.doPush) {
      ptr.push := ptr.push + 1
    }

    ram.write(
      address = ptr.push,
      data = io.push.payload,
      enable = ptr.doPush
    )

  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop
    ptr.doPop := addressGen.fire

    val rtCnt = UpCounter(tWr, ptr.doPop)
    val fxCnt = UpCounter(resFw / pPx, rtCnt.willOverflow)
    val fyCnt = UpCounter(resFh, fxCnt.willOverflow)
    ptr.arb.empty.decrCond := rtCnt.willOverflow
    when (ptr.doPop) {
      ptr.pop := ptr.pop + 1
    }

    val readArbitration = addressGen.m2sPipe()
    val readPort = ram.readSyncPort
    readPort.cmd := addressGen.toFlowFire

    val lastRt = RegNextWhen(rtCnt.willOverflowIfEna, addressGen.ready)
    val lastRtFxFy = RegNextWhen(rtCnt.willOverflowIfEna &
      fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna, addressGen.ready)
    ptr.arb.full.incrCond := lastRt & readArbitration.fire


    val ioPop = readArbitration.translateWith(readPort.rsp.asBits).m2sPipe().
      addFragmentLast(RegNextWhen(lastRtFxFy, readArbitration.ready, False))
    io.pop.arbitrationFrom(ioPop)
    io.pop.payload.data := ioPop.fragment
    io.pop.last := ioPop.last
    io.pop.keep.setAll()
  }

}
