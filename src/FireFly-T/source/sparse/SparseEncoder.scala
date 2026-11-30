import spinal.core._
import spinal.lib._
import spinal.lib.misc.pipeline._

import scala.collection.mutable.ArrayBuffer
import scala.math._
import scala.language.postfixOps


case class SparseEncoderCtrlInPort() extends Bundle {
  val lastFxy = Bool()
  val lastPxCiKxy = Bool()
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
}

object SparseEncoderCtrlInPort {
  def apply(weightMuxCtrlInPort: WeightMuxCtrlInPort) = {
    val ret = new SparseEncoderCtrlInPort()
    ret.lastFxy := weightMuxCtrlInPort.lastFxy
    ret.lastPxCiKxy := weightMuxCtrlInPort.lastPxCiKxy
    ret.lastPxCiKxyFx := weightMuxCtrlInPort.lastPxCiKxyFx
    ret.lastPxCiKxyFxy := weightMuxCtrlInPort.lastPxCiKxyFxy
    ret.lastPxCiKxyFxyCo := weightMuxCtrlInPort.lastPxCiKxyFxyCo
    ret.opMode := weightMuxCtrlInPort.opMode
    ret.mxpEna := weightMuxCtrlInPort.mxpEna
    ret.resInEna := weightMuxCtrlInPort.resInEna
    ret.resOutEna := weightMuxCtrlInPort.resOutEna
    ret
  }
}

case class SparseEncoderCtrlOutPort(dataTile: Int, muxPerWorker: Int,
                                    workerThread: Int, workerBlock: Int) extends Bundle {
  val ren = Bool()
  val ack = Vec(Vec(Bool(), workerThread), workerBlock)
  val sel = Vec(Vec(Vec(DataValidPair(UInt(log2Up(dataTile) bits)), muxPerWorker), workerThread), workerBlock)
  val last = Vec(Bool(), workerBlock)
  val ready = Vec(Vec(Bool(), workerThread), workerBlock)
  val enable = Vec(Bool(), workerBlock)
  val lastFxy = Bool()
  val lastPxCiKxy = Bool()
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
}

case class SparseEncoder(dataTile: Int, muxPerWorker: Int,
                           workerThread: Int, workerBlock: Int) extends Component{

  assert(workerThread * muxPerWorker <= dataTile)
  val scale = if (isPow2(muxPerWorker)) log2Up(muxPerWorker) else 0

  // (workerBlock, data) -> (workerBlock, workerThread, muxPerWorker, data)
  val io = new Bundle {
    val input = slave(Stream(Vec(Bits(dataTile bits), workerBlock)))
    val output = Vec(master(Flow(Fragment(
      Vec(Vec(DataValidPair(UInt(log2Up(dataTile) bits)), muxPerWorker), workerThread)))), workerBlock)
    val ctrlIn = in(SparseEncoderCtrlInPort())
    val ctrlOut = out(SparseEncoderCtrlOutPort(dataTile, muxPerWorker, workerThread, workerBlock))
  }

  case class ForkPort() extends Bundle {
    val bitMap = Vec(Bits(dataTile bits), workerBlock)
    val scaleTracker = Vec(UInt(log2Up(1 + ((1 << log2Up(dataTile + 1)) + muxPerWorker) / (1 << scale)) bits), workerBlock)
    val ctrl = SparseEncoderCtrlInPort()
  }

  case class TrackerPort() extends Bundle {
    val data = Bits(dataTile bits)
    val tracker = UInt(log2Up(dataTile + 1) - scale + 1 bits)
  }

  noIoPrefix()

  val stage = ArrayBuffer[Link]()
  val popCnt = Node()

  // CountOne for input data
  popCnt.arbitrateFrom(io.input)
  val cnt = io.input.payload.map(CountOne(_))
  val ScaleCnt = popCnt.insert(Vec(cnt.map(c => c(scale until widthOf(c)))))
  val ScaleCarry = popCnt.insert(Vec(cnt.map(c => c(0 until scale).orR)))
  val BitMap = popCnt.insert(io.input.payload)
  val Ctrl = popCnt.insert(io.ctrlIn)

  // Tracker for registered ready signals
  val tracker = Node()
  val trackerS2M = Node()
  val trackerM2S = Node()
  val ScaleTracker = tracker.insert(Vec((0 until workerBlock).map { b =>
    U(((1 << log2Up(dataTile + 1)) + muxPerWorker) / (1 << scale)) -
      tracker(ScaleCnt)(b) - {if (scale != 0) tracker(ScaleCarry)(b).asUInt else 0} }))

  stage += StageLink(popCnt, tracker)
  stage += S2MLink(tracker, trackerS2M)
  stage += StageLink(trackerS2M, trackerM2S)

  // Forking the data for each worker
  val fork = Seq.fill(workerBlock)(Node())
  val forkM2S = Seq.fill(workerBlock)(Stream(ForkPort()))
  // Notice that StreamFifoLowLatency will induce extra LUT usage
  // Choose the same FIFO type as the one used in the weight dispatch
  val forkFifo = Seq.fill(workerBlock)(StreamFifo(ForkPort(), depth = 1))
  (forkFifo, fork, forkM2S).zipped.foreach { (fifo, f, fm2s) =>
    fifo.io.push.valid := f.valid
    fifo.io.push.payload.bitMap := f(BitMap)
    fifo.io.push.payload.scaleTracker := f(ScaleTracker)
    fifo.io.push.payload.ctrl := f(Ctrl)
    f.ready := fifo.io.push.ready
    fifo.io.pop >> fm2s
  }

  stage += ForkLink(trackerM2S, fork)

  val dispatch = Vec(Vec(Stream(Fragment(TrackerPort())), workerThread), workerBlock)
  val dispatchReadyAndR = dispatch.map(_.map(_.ready).andR)
  val dispatchReadyOrR = dispatch.map(_.map(_.ready).orR)
  val async = (0 until workerBlock).map(b =>
    RegNextWhen(!forkM2S(b).ctrl.lastPxCiKxy, forkM2S(b).fire, True))
  val ack = (0 until workerBlock).map(b => OHMasking.firstV2(dispatch(b).map(_.ready).asBits).asBools)
  (0 until workerBlock).foreach { b =>
    forkM2S(b).ready := Mux(async(b), dispatchReadyOrR(b), dispatchReadyAndR.andR)
    dispatch(b).map(_.valid).zip(ack(b)).zipWithIndex.foreach { case ((v, r), i) =>
      if (i == 0) v := forkM2S(b).valid & (r & async(b) | dispatchReadyAndR.andR)
      else v := forkM2S(b).valid & r & async(b) }
    (0 until workerThread).foreach { t =>
      dispatch(b)(t).data := forkM2S(b).bitMap(b)
      dispatch(b)(t).tracker := forkM2S(b).scaleTracker(b) }
  }

  // Register for the processing of priority encoder
  val dispatchRValid = (0 until workerBlock).map(b => dispatch(b).map(d => RegNextWhen(d.valid, d.ready, False)))
  val dispatchRData = (0 until workerBlock).map(b => dispatch(b).map(d => RegInit(d.payload.getZero)))
  val dispatchRLast = (0 until workerBlock).map(b =>
    RegNextWhen(forkM2S(b).ctrl.lastPxCiKxy, forkM2S(b).fire))
  val dispatchRLastPxCiKxyFx = RegNextWhen(forkM2S.head.ctrl.lastPxCiKxyFx, forkM2S.head.fire)
  val dispatchRLastPxCiKxyFxy = RegNextWhen(forkM2S.head.ctrl.lastPxCiKxyFxy, forkM2S.head.fire)
  val dispatchRLastPxCiKxyFxyCo = RegNextWhen(forkM2S.head.ctrl.lastPxCiKxyFxyCo, forkM2S.head.fire)
  val dispatchROpMode = RegNextWhen(forkM2S.head.ctrl.opMode, forkM2S.head.ready)
  val dispatchRMxpEna = RegNextWhen(forkM2S.head.ctrl.mxpEna, forkM2S.head.ready)
  val dispatchRResInEna = RegNextWhen(forkM2S.head.ctrl.resInEna, forkM2S.head.ready)
  val dispatchRResOutEna = RegNextWhen(forkM2S.head.ctrl.resOutEna, forkM2S.head.ready)

  // Downstream of priority encoder
  val encoderRValid = (0 until workerBlock).map(b => dispatchRValid(b).map(d => RegNext(d, False)))
  val encoder = Vec(Flow(Fragment(Vec(Vec(Bits(dataTile bits), muxPerWorker), workerThread))), workerBlock)
  val encoderM2S = encoder.map(_.m2sPipe())
  (encoder, dispatchRValid).zipped.foreach(_.valid := _.orR)

  val priorityEncoder = Seq.fill(workerBlock)(Seq.fill(workerThread)(PriorityEncoder(dataTile, muxPerWorker, 4)))
  val prioritySel = encoderM2S.map(_.fragment.map(_.map(PrioritySel(_))))

  val stride = if (scale == 0) muxPerWorker else 1
  for {
    b <- 0 until workerBlock
    t <- 0 until workerThread
  } {
    priorityEncoder(b)(t).io.inputs := dispatchRData(b)(t).data
    when (dispatch(b)(t).ready) {
      dispatchRData(b)(t).data := dispatch(b)(t).data
      dispatchRData(b)(t).tracker := dispatch(b)(t).tracker
    } elsewhen (dispatchRValid(b)(t)) {
      dispatchRData(b)(t).data := priorityEncoder(b)(t).io.next
      dispatchRData(b)(t).tracker := dispatchRData(b)(t).tracker + U(stride)
    }
    encoder(b).fragment(t) := priorityEncoder(b)(t).io.outputs
    dispatch(b)(t).ready := dispatchRData(b)(t).tracker.msb | !dispatchRValid(b)(t)
    (io.output(b).fragment(t), prioritySel(b)(t)).zipped.foreach { (o, s) =>
      o.data := s.dropHigh(1).asUInt
      o.vld := s.msb & encoderRValid(b)(t)
    }
  }

  val ioOutputLastPxCiKxyFx = RegNext(dispatchRLastPxCiKxyFx & dispatchReadyAndR.head)
  val ioOutputLastPxCiKxyFxy = RegNext(dispatchRLastPxCiKxyFxy & dispatchReadyAndR.head)
  val ioOutputLastPxCiKxyFxyCo = RegNext(dispatchRLastPxCiKxyFxyCo & dispatchReadyAndR.head)
  val ioOutputOpMode = RegNext(dispatchROpMode)
  val ioOutputMxpEna = RegNext(dispatchRMxpEna)
  val ioOutputResInEna = RegNext(dispatchRResInEna)
  val ioOutputResOutEna = RegNext(dispatchRResOutEna)
  (0 until workerBlock).foreach { b =>
    encoder(b).last := dispatchRLast(b) & dispatchReadyAndR(b)
    io.output(b).last := encoderM2S(b).last
    io.output(b).valid := encoderM2S(b).valid }

  // Delay 0
  // Delay 1
  io.ctrlOut.ren := RegNext(trackerS2M.isFiring, False)
  io.ctrlOut.lastPxCiKxy := RegNext(trackerS2M(Ctrl).lastPxCiKxy)
  io.ctrlOut.lastFxy := RegNext(trackerS2M(Ctrl).lastFxy)
  io.ctrlOut.sel := RegNext(Vec(io.output.map(_.fragment)))
  io.ctrlOut.last := RegNext(Vec(io.output.map(_.last)))
  io.ctrlOut.lastPxCiKxyFx := RegNext(ioOutputLastPxCiKxyFx)
  io.ctrlOut.lastPxCiKxyFxy := RegNext(ioOutputLastPxCiKxyFxy)
  io.ctrlOut.lastPxCiKxyFxyCo := RegNext(ioOutputLastPxCiKxyFxyCo)
  io.ctrlOut.opMode := RegNext(ioOutputOpMode)
  io.ctrlOut.mxpEna := RegNext(ioOutputMxpEna)
  io.ctrlOut.resInEna := RegNext(ioOutputResInEna)
  io.ctrlOut.resOutEna := RegNext(ioOutputResOutEna)
  // Delay 2
  io.ctrlOut.ack := RegNext(Vec(
    (RegNext(Vec(forkM2S.map(_.valid)), Vec(forkM2S.map(_.valid)).getZero),
      RegNext(Vec(forkM2S.map(_.ready)), Vec(forkM2S.map(_.ready)).getZero),
      RegNext(Vec(ack), Vec(ack).getZero)).zipped.map((v, r, a) => Vec(a.map(_ & v & r)))), io.ctrlOut.ack.getZero)
  io.ctrlOut.ready := Delay(Vec(dispatch.map(d => Vec(d.map(_.ready)))), 2)
  io.ctrlOut.enable := RegNext(Vec(
    (RegNext(Vec(fork.map(_.valid)), Vec(fork.map(_.valid)).getZero),
      RegNext(Vec(fork.map(_.ready)), Vec(fork.map(_.ready)).getZero)).
      zipped.map((v, r) => v & r)), io.ctrlOut.enable.getZero)

  Builder(stage)
}
