import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.util.Random
import scala.language.postfixOps


case class SparseEngineResInBufferCtrlOutPort() extends Bundle {
  val emptyTrackerIncr = Bool()
}

case class SparseEngineResInBuffer(axiDataWidth: Int, residualWidth: Int,
                                   pPx: Int, pTs: Int, pWr: Int, tWr: Int, depth: Int) extends Component {

  require(axiDataWidth == pPx * pTs * pWr * residualWidth)

  val io = new Bundle {
    val push = slave(Axi4Stream(Axi4StreamConfig(
      dataWidth = axiDataWidth / 8, useKeep = true, useLast = true)))
    val pop = master(Stream(Vec(Vec(SInt(residualWidth bits), pWr), pPx * pTs))) // (pPx * pTs) * pWr
    val ctrlOut = out(SparseEngineResInBufferCtrlOutPort())
  }

  noIoPrefix()


  val ram = Mem(Bits(axiDataWidth bits), depth)

  val ptr = new Area {
    val doPush, doPop = Bool()
    val nFull, nEmpty = Bool()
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
          nFull := value.msb
        }
      }
    }
  }

  val push = new Area {
    io.push.ready := ptr.nFull
    ptr.doPush := io.push.fire


    val rtCnt = UpCounter(tWr, ptr.doPush)
    ptr.arb.empty.incrCond := rtCnt.willOverflow
    ptr.arb.full.decrCond := rtCnt.willOverflow
    io.ctrlOut.emptyTrackerIncr := ptr.arb.empty.incrCond

    when (ptr.doPush) {
      ptr.push := ptr.push + 1
    }

    ram.write(
      enable = ptr.doPush,
      address = ptr.push,
      data = io.push.payload.data
    )


  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop
    ptr.doPop := addressGen.fire

    val rtCnt = UpCounter(tWr, ptr.doPop)
    ptr.arb.empty.decrCond := rtCnt.willOverflow
    when (ptr.doPop) {
      ptr.pop := ptr.pop + 1
    }

    val readArbitration = addressGen.m2sPipe()
    val readPort = ram.readSyncPort
    readPort.cmd := addressGen.toFlowFire


    val lastRt = RegNextWhen(rtCnt.willOverflowIfEna, addressGen.ready)
    ptr.arb.full.incrCond := lastRt & readArbitration.fire
    val readPortRsp = cloneOf(io.pop.payload)
    readPortRsp.assignFromBits(readPort.rsp)
    io.pop << readArbitration.translateWith(readPortRsp).m2sPipe()
  }

}
