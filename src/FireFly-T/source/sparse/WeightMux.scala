import spinal.core._
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps

case class WeightMuxCtrlInPort() extends Bundle {
  val lastFxy = Bool()
  val lastPxCiKxy = Bool()
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
  val opMask = Bits(4 bits)
  val convFullTrackerDecrCond = Bool()
  val attnQFullTrackerDecrCond = Bool()
  val attnKFullTrackerDecrCond = Bool()
  val attnVFullTrackerDecrCond = Bool()
  val resInEmptyTrackerDecrCond = Bool()
  val resOutFullTrackerDecrCond = Bool()
  val resInEmptyTrackerIncr = Bool()
  val convNFull = Bool()            // Conv Buffer
  val attnQNFull = Bool()           // Attn Buffer
  val attnKNFull = Bool()           // Attn Buffer
  val attnVNFull = Bool()           // Attn Buffer
  val resOutNFull = Bool()          // Residual Buffer
  val neuronNEmpty = Bool()         // Bias/Threshold Buffer
}

object WeightMuxCtrlInPort {
  def apply(im2col: Im2colCtrlOutPort,
            conv: SparseEngineConvBufferCtrlOutPort,
            attnQ: SparseEngineAttnQBufferCtrlOutPort,
            attnK: SparseEngineAttnKBufferCtrlOutPort,
            attnV: SparseEngineAttnVBufferCtrlOutPort,
            resIn: SparseEngineResInBufferCtrlOutPort,
            resOut: SparseEngineResOutBufferCtrlOutPort,
            neuronNEmpty: Bool) = {
    val ret = new WeightMuxCtrlInPort()
    // Note that the range of `pop_lastCi` is determined by `tCi / pPx`,
    // so we should use 'lastPxCiKxy' to indicate the last data of the kernel.
    ret.lastFxy := im2col.pop_lastFxy
    ret.lastPxCiKxy := im2col.pop_lastPxCiKxy
    ret.lastPxCiKxyFx := im2col.pop_lastPxCiKxyFx
    ret.lastPxCiKxyFxy := im2col.pop_lastPxCiKxyFxy
    ret.lastPxCiKxyFxyCo := im2col.pop_lastPxCiKxyFxyCo
    ret.opMode := im2col.pop_opMode
    ret.mxpEna := im2col.pop_mxpEna
    ret.resInEna := im2col.pop_resInEna
    ret.resOutEna := im2col.pop_resOutEna
    ret.opMask := im2col.pop_opMask
    ret.convFullTrackerDecrCond := im2col.pop_convFullTrackerDecrCond
    ret.attnQFullTrackerDecrCond := im2col.pop_attnQFullTrackerDecrCond
    ret.attnKFullTrackerDecrCond := im2col.pop_attnKFullTrackerDecrCond
    ret.attnVFullTrackerDecrCond := im2col.pop_attnVFullTrackerDecrCond
    ret.resInEmptyTrackerDecrCond := im2col.pop_resInEmptyTrackerDecrCond
    ret.resOutFullTrackerDecrCond := im2col.pop_resOutFullTrackerDecrCond
    ret.resInEmptyTrackerIncr := resIn.emptyTrackerIncr
    ret.convNFull := conv.nFull
    ret.attnQNFull := attnQ.nFull
    ret.attnKNFull := attnK.nFull
    ret.attnVNFull := attnV.nFull
    ret.resOutNFull := resOut.nFull
    ret.neuronNEmpty := neuronNEmpty
    ret
  }
}

case class WeightMuxCtrlOutPort() extends Bundle {
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val convFullTrackerDecr = Bool()   // Conv Buffer
  val attnQFullTrackerDecr = Bool()  // Attn Buffer
  val attnKFullTrackerDecr = Bool()  // Attn Buffer
  val attnVFullTrackerDecr = Bool()  // Attn Buffer
  val resOutFullTrackerDecr = Bool() // Residual Buffer
  val neuronEmptyTrackerDecr = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
}

case class WeightMux(initWeight: Seq[Seq[Seq[Int]]],
                       dataWidth: Int, dataTile: Int,
                       wDataDepth: Int, wFifoDepth: Int,
                       resDepth: Int, muxPerWorker: Int,
                       workerThread: Int, workerBlock: Int,
                       writeBatch: Int, writeStep: Int,
                       readBatch: Int, readStep: Int) extends Component {

  assert(writeStep * writeBatch == initWeight.length &&
    readStep * readBatch == initWeight.length &&
    initWeight.map(_.length).distinct.length == 1)

  // (workerBlock, dataTile) -> (workerBlock, workerThread, muxPerWorker, readBatch, data)
  val io = new Bundle {
    val input = slave(Stream(Vec(Bits(dataTile bits), workerBlock)))
    val wCmd = slave(Stream(Vec(Vec(Bits(dataWidth bits), dataTile), writeBatch)))
    val output = Vec(Vec(master(Flow(Fragment(Vec(Vec(DataValidPair(
      Vec(Bits(dataWidth bits), readBatch)), muxPerWorker), workerThread)))), workerBlock), readStep)
    val ctrlIn = in(WeightMuxCtrlInPort())
    val ctrlOut = out(WeightMuxCtrlOutPort())
  }

  noIoPrefix()
  import io.ctrlIn._


  val sparseEncoder = SparseEncoder(dataTile, muxPerWorker, workerThread, workerBlock)

  val weight = new Area {
    val rCmd = Vec(Flow(UInt(log2Up(wDataDepth) bits)), readStep)
    (0 until readStep).foreach(s =>
      if (s == 0) rCmd(s).valid := sparseEncoder.io.ctrlOut.ren
      else rCmd(s).valid := RegNext(rCmd(s - 1).valid, False))

    val nEmpty, nFull = Bool()
    val weightWriteDemux = WeightWriteDemux(wDataDepth, dataWidth, dataTile,
      writeBatch, writeStep, wFifoDepth, initWeight.head.length % (1 << log2Up(wDataDepth)))
    io.wCmd >> weightWriteDemux.io.input
    val wCmd = weightWriteDemux.io.output
    weightWriteDemux.io.popReady := nFull

    val ramDepth = 1 << log2Up(wDataDepth)
    val ptrDepth = 1 << (log2Up(wDataDepth) + 1)
    val stock = initWeight.head.length
    val full = new Area {
      val initTracker = ptrDepth - 1 - stock
      val tracker = new CounterUpDownFMax(ptrDepth, initTracker) {
        incr := Delay(sparseEncoder.io.ctrlOut.lastFxy & rCmd.head.valid, readStep, init = False)
        decr := weightWriteDemux.io.addrIncr
        nFull := value.msb
      }
    }
    val empty = new Area {
      val initTracker = ramDepth - 1 + stock
      val trace = RegInit(False)
        .setWhen(sparseEncoder.io.input.fire & lastPxCiKxy & !lastFxy)
        .clearWhen(sparseEncoder.io.input.fire & lastPxCiKxy & lastFxy)
      val tracker = new CounterUpDownFMax(ptrDepth, initTracker) {
        incr := weightWriteDemux.io.addrIncr
        decr := sparseEncoder.io.input.fire &
          ((lastPxCiKxy & lastFxy) | (!trace & (!lastPxCiKxy | lastFxy)))
        nEmpty := value.msb
      }
    }

    val readAddr = RegInit(U(0, log2Up(wDataDepth) bits))
    val baseAddr = RegInit(U(0, log2Up(wDataDepth) bits))
    when (rCmd.head.valid) {
      readAddr := readAddr + 1
      when (sparseEncoder.io.ctrlOut.lastPxCiKxy) {
        readAddr := baseAddr
        when (sparseEncoder.io.ctrlOut.lastFxy) {
          baseAddr := readAddr + 1
          readAddr := readAddr + 1
        }
      }
    }

    (0 until readStep).foreach(s =>
      if (s == 0) rCmd(s).payload := readAddr
      else rCmd(s).payload := RegNext(rCmd(s - 1).payload, rCmd(s).payload.getZero))
  }

  val residual = new Area {
    val ramDepth = 1 << log2Up(resDepth)
    val ptrDepth = 1 << (log2Up(resDepth) + 1)
    val nEmpty = Bool()
    val empty = new Area {
      val initTracker = ramDepth - 1
      val tracker = new CounterUpDownFMax(ptrDepth, initTracker) {
        incr := resInEmptyTrackerIncr
        decr := sparseEncoder.io.input.fire & resInEmptyTrackerDecrCond
        nEmpty := value.msb
      }
    }
  }

  val inputContinueCond = weight.nEmpty & neuronNEmpty &
    (!resInEna | residual.nEmpty) & (!resOutEna | resOutNFull) &
    (opMask & (attnVNFull ## attnQNFull ## attnKNFull ## convNFull)).orR
  io.input.continueWhen(inputContinueCond) >> sparseEncoder.io.input
  sparseEncoder.io.ctrlIn := SparseEncoderCtrlInPort(io.ctrlIn)
  io.ctrlOut.convFullTrackerDecr := sparseEncoder.io.input.fire & convFullTrackerDecrCond
  io.ctrlOut.attnQFullTrackerDecr := sparseEncoder.io.input.fire & attnQFullTrackerDecrCond
  io.ctrlOut.attnKFullTrackerDecr := sparseEncoder.io.input.fire & attnKFullTrackerDecrCond
  io.ctrlOut.attnVFullTrackerDecr := sparseEncoder.io.input.fire & attnVFullTrackerDecrCond
  io.ctrlOut.resOutFullTrackerDecr := sparseEncoder.io.input.fire & resOutFullTrackerDecrCond
  io.ctrlOut.neuronEmptyTrackerDecr := sparseEncoder.io.input.fire & lastPxCiKxyFxy

  val weightMem = initWeight.map { w =>
    val paddedWeight = w.padTo(1 << log2Up(wDataDepth), Seq.fill(dataTile)(0))
    Mem(Vec(Bits(dataWidth bits), dataTile), Vec(paddedWeight.map(weight => Vec(weight.map(B(_, dataWidth bits)))))) }
  val weightFlow = (0 until readStep).map(s =>
    AnyMemReadSync.fork(weightMem.grouped(readBatch).toSeq(s), weight.rCmd(s)))
  (0 until writeStep).foreach(s =>
    AnyMemWriteSync.fork(weightMem.grouped(writeBatch).toSeq(s), weight.wCmd(s)))

  val weightDispatch = Seq.fill(readStep)(
    WeightDispatch(dataWidth, dataTile, muxPerWorker, workerThread, workerBlock, readBatch))
  (0 until readStep).foreach(s => {
    weightFlow(s) ~ Vec(weightFlow(s).payload.transpose.map(Vec(_))) >> weightDispatch(s).io.input
    weightDispatch(s).io.ctrlIn := (if (s == 0) WeightDispatchCtrlInPort(sparseEncoder.io.ctrlOut)
    else RegNext(weightDispatch(s - 1).io.ctrlIn, weightDispatch(s).io.ctrlIn.getZero))
    (weightDispatch(s).io.output, io.output(s)).zipped.foreach(_ >> _)
  })

  io.ctrlOut.lastPxCiKxyFx := Delay(sparseEncoder.io.ctrlOut.lastPxCiKxyFx, readStep - 1)
  io.ctrlOut.lastPxCiKxyFxy := Delay(sparseEncoder.io.ctrlOut.lastPxCiKxyFxy, readStep - 1)
  io.ctrlOut.lastPxCiKxyFxyCo := Delay(sparseEncoder.io.ctrlOut.lastPxCiKxyFxyCo, readStep - 1)
  io.ctrlOut.opMode := Delay(sparseEncoder.io.ctrlOut.opMode, readStep - 1)
  io.ctrlOut.mxpEna := Delay(sparseEncoder.io.ctrlOut.mxpEna, readStep - 1)
  io.ctrlOut.resInEna := Delay(sparseEncoder.io.ctrlOut.resInEna, readStep - 1)
  io.ctrlOut.resOutEna := Delay(sparseEncoder.io.ctrlOut.resOutEna, readStep - 1)

}
