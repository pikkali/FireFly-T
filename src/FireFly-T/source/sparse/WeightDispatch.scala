import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps


// ack -> 1-bit signal indicating that the worker is responsible for processing the input data
// sel -> dataValidPair for each multiplexer within each worker
// ready -> 1-bit signal indicating if the worker is ready to receive new data
// enable -> 1-bit signal enabling the pipeline for a single processing cycle
case class WeightDispatchCtrlInPort(dataTile: Int, muxPerWorker: Int,
                                    workerThread: Int, workerBlock: Int) extends Bundle {
  val ack = Vec(Vec(Bool(), workerThread), workerBlock)
  val sel = Vec(Vec(Vec(DataValidPair(UInt(log2Up(dataTile) bits)), muxPerWorker), workerThread), workerBlock)
  val last = Vec(Bool(), workerBlock)
  val ready = Vec(Vec(Bool(), workerThread), workerBlock)
  val enable = Vec(Bool(), workerBlock)
}

object WeightDispatchCtrlInPort {
  def apply(sparseEncoder: SparseEncoderCtrlOutPort) = {
    val ret = new WeightDispatchCtrlInPort(sparseEncoder.dataTile,
      sparseEncoder.muxPerWorker, sparseEncoder.workerThread, sparseEncoder.workerBlock)
    ret.ack := sparseEncoder.ack
    ret.sel := sparseEncoder.sel
    ret.last := sparseEncoder.last
    ret.ready := sparseEncoder.ready
    ret.enable := sparseEncoder.enable
    ret
  }
}

case class WeightDispatch(dataWidth: Int, dataTile: Int, muxPerWorker: Int,
                            workerThread: Int, workerBlock: Int, readBatch: Int) extends Component {

  // (dataTile, readBatch, data) -> (workerBlock, workerThread, muxPerWorker, readBatch, data)
  val io = new Bundle {
    val input = slave(Flow(Vec(Vec(Bits(dataWidth bits), readBatch), dataTile)))
    val output = Vec(master(Flow(Fragment(Vec(Vec(
      DataValidPair(Vec(Bits(dataWidth bits), readBatch)), muxPerWorker), workerThread)))), workerBlock)
    val ctrlIn = in(WeightDispatchCtrlInPort(dataTile, muxPerWorker, workerThread, workerBlock))
  }

  noIoPrefix()

  // Level 1 -> Hold Input and Fork for Pixel and Time Step workerBlock
  val publicData = RegNextWhen(io.input.payload, io.input.valid)

  // Level 2 -> Buffer Data and Valid

  // Notice that StreamFifoLowLatency will induce extra LUT usage
  // Choose the same FIFO type as the one used in the sparse decoder
  val forkDataBuffer = Seq.fill(workerBlock)(StreamFifo(cloneOf(publicData), depth = 1))
  for { p <- 0 until workerBlock } {
    forkDataBuffer(p).io.push.valid := io.ctrlIn.enable(p)
    forkDataBuffer(p).io.push.payload := publicData
    forkDataBuffer(p).io.pop.ready := io.ctrlIn.ack(p).orR
  }

  // Level 3.1 -> Dispatch Data
  val dispatchValid = (0 until workerBlock).map { p =>
    (0 until workerThread).map { w =>
      RegInit(False).clearWhen(io.ctrlIn.ready(p)(w)).setWhen(io.ctrlIn.ack(p)(w)) } }
  val dispatchData = (0 until workerBlock).map { p =>
    (0 until workerThread).map { w =>
      RegNextWhen(forkDataBuffer(p).io.pop.payload, io.ctrlIn.ack(p)(w)) } }
  // Level 3.2 -> Mux Data
  (io.output, dispatchValid).zipped.foreach(_.valid := _.orR)
  for { pw <- 0 until workerBlock
        w <- 0 until workerThread
        m <- 0 until muxPerWorker } {
    (io.output(pw).fragment(w)(m).data, dispatchData(pw)(w).transpose).zipped.foreach(_ := _(io.ctrlIn.sel(pw)(w)(m).data))
    io.output(pw).fragment(w)(m).vld := dispatchValid(pw)(w) & io.ctrlIn.sel(pw)(w)(m).vld
  }
  (io.output, io.ctrlIn.last).zipped.foreach(_.last := _)
}

object WeightDispatch {
  def main(args: Array[String]): Unit = {
    SpinalVerilog(WeightDispatch(dataWidth = 4, dataTile = 16,
      muxPerWorker = 2, workerThread = 2, workerBlock = 8, readBatch = 64))
  }
}