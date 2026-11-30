import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

case class DenseNeuronPEIndCtrlInPort(biasWidth: Int, threshWidth: Int,
                                      neuronThread: Int) extends Bundle {
  val bias = Vec(SInt(biasWidth bits), neuronThread)
  val thresh = Vec(SInt(threshWidth bits), neuronThread)
}

case class DenseNeuronPECtrlInPort(scaleWidth: Int, biasWidth: Int,
                                   threshWidth: Int, neuronThread: Int) extends Bundle {
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
  val scale = UInt(scaleWidth bits)
  val bias = Vec(SInt(biasWidth bits), neuronThread)
  val thresh = Vec(SInt(threshWidth bits), neuronThread)
}

object DenseNeuronPECtrlInPort {
  def apply(residualScale: UInt,
            denseInt12XAddPE: DenseInt12XAddPECtrlOutPort,
            ctrlBuffer: CtrlBufferOutPort) = {
    val ret = new DenseNeuronPECtrlInPort(widthOf(residualScale),
      ctrlBuffer.biasWidth, ctrlBuffer.threshWidth, ctrlBuffer.readBatch)
    ret.lastPxCiKxyFx := denseInt12XAddPE.lastPxCiKxyFx
    ret.lastPxCiKxyFxy := denseInt12XAddPE.lastPxCiKxyFxy
    ret.lastPxCiKxyFxyCo := denseInt12XAddPE.lastPxCiKxyFxyCo
    ret.opMode := denseInt12XAddPE.opMode
    ret.mxpEna := denseInt12XAddPE.mxpEna
    ret.resInEna := denseInt12XAddPE.resInEna
    ret.resOutEna := denseInt12XAddPE.resOutEna
    ret.scale := residualScale
    ret.bias := ctrlBuffer.neuron.bias
    ret.thresh := ctrlBuffer.neuron.thresh
    ret
  }
}

case class DenseNeuronPECtrlOutPort() extends Bundle {
  val shiftRs = Bool()
  val shiftCo = Bool()
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
  val shiftScale = Bool()
}

case class DenseNeuronPEIndCtrlOutPort() extends Bundle {
  val shiftRs = Bool()
  val shiftCo = Bool()
}

object DenseNeuronPEIndCtrlOutPort {
  def apply(denseNeuronPE: DenseNeuronPECtrlOutPort) = {
    val ret = new DenseNeuronPEIndCtrlOutPort()
    ret.shiftRs := denseNeuronPE.shiftRs
    ret.shiftCo := denseNeuronPE.shiftCo
    ret
  }
}


case class DenseNeuronPE(fracWidth: Int, scaleWidth: Int,
                           pSumWidth: Int, resWidth: Int,
                           biasWidth: Int, threshWidth: Int,
                           fifoDepth: Int, rpCo: Int, pTs: Int, pPx: Int) extends Component {

  // (tile, data) -> (parallelism, workerNum, muxPerWorker, data)
  val io = new Bundle {
    val input = Vec(Vec(slave(Flow(Vec(SInt(pSumWidth bits), rpCo))), pTs), pPx)
    val resInput = slave(Stream(Vec(Vec(SInt(resWidth bits), rpCo), pPx * pTs)))
    val output = master(Flow(Vec(Vec(Bits(rpCo bits), pTs), pPx)))
    val resOutput = master(Flow(Vec(Vec(SInt(resWidth bits), rpCo), pPx * pTs)))
    val ctrlIn = in(DenseNeuronPECtrlInPort(scaleWidth, biasWidth, threshWidth, rpCo))
    val ctrlOut = out(DenseNeuronPECtrlOutPort())
  }

  noIoPrefix()

  case class CtrlFifoPort() extends Bundle {
    val lastPxCiKxyFx = Bool()
    val lastPxCiKxyFxy = Bool()
    val lastPxCiKxyFxyCo = Bool()
    val opMode = Bool()
    val mxpEna = Bool()
    val resInEna = Bool()
    val resOutEna = Bool()
  }

  val pSumFifo = Seq.fill(pPx, pTs)(
    StreamFifo(Vec(SInt(pSumWidth bits), rpCo), fifoDepth, forFMax = true))
  val pSumMerge = StreamJoin.vec(pSumFifo.flatMap(_.map(_.io.pop.m2sPipe()))).toFlow

  val ctrlFifo = StreamFifo(CtrlFifoPort(), fifoDepth)
  val ctrlPop = ctrlFifo.io.pop.m2sPipe()

  val pSumAddResIn = pSumMerge.translateWith(
    Vec(Seq.tabulate(pPx * pTs, rpCo)((pxpt, rp) =>
      Mux(ctrlPop.resInEna, pSumMerge.payload(pxpt)(rp) + io.resInput.payload(pxpt)(rp),
        pSumMerge.payload(pxpt)(rp))).map(Vec(_)))).m2sPipe()

  val pSumAddBias = pSumAddResIn.translateWith(
    Vec(Seq.tabulate(pPx * pTs, rpCo)((pxpt, rp) =>
      pSumAddResIn.payload(pxpt)(rp) + io.ctrlIn.bias(rp)).map(Vec(_)))).m2sPipe()

  val quantEna = Delay(ctrlPop.resOutEna, 2, init = False)
  val pSumQuant = pSumAddBias.takeWhen(quantEna).translateWith(
    Vec.tabulate(pPx * pTs)(pxpt => Vec.tabulate(rpCo)(rp =>
      ((pSumAddBias.payload(pxpt)(rp) * io.ctrlIn.scale.intoSInt) >> fracWidth).resize(resWidth)))).m2sPipe()
  io.ctrlOut.shiftScale := pSumAddBias.fire & quantEna & Delay(ctrlPop.lastPxCiKxyFxyCo, 2, init = False)

  // (neuronBlock, timeStep, timeStepHistory, neuronThread)
  // Notice that it is lossy computation, since ((a // 2) + b) // 2 + c != a // 4 + b // 2 + c
  val pSumCompare = pSumAddBias.translateWith(
    Vec.tabulate(pPx * pTs) { pxpt =>
      Vec.tabulate(pxpt % pTs + 1) { ts =>
        val sliced = pSumAddBias.payload.slice(pxpt - ts, pxpt + 1).transpose
        val shift = sliced.map(_.zipWithIndex.map { case (s, i) => (s >> (ts - i + 1)).resize(pSumWidth) })
        Vec((shift, io.ctrlIn.thresh).zipped.map(_.reduce(_ + _) > _)) } }).m2sPipe()

  ctrlFifo.io.push.valid := io.input.head.head.valid
  ctrlFifo.io.push.lastPxCiKxyFx := io.ctrlIn.lastPxCiKxyFx
  ctrlFifo.io.push.lastPxCiKxyFxy := io.ctrlIn.lastPxCiKxyFxy
  ctrlFifo.io.push.lastPxCiKxyFxyCo := io.ctrlIn.lastPxCiKxyFxyCo
  ctrlFifo.io.push.opMode := io.ctrlIn.opMode
  ctrlFifo.io.push.mxpEna := io.ctrlIn.mxpEna
  ctrlFifo.io.push.resInEna := io.ctrlIn.resInEna
  ctrlFifo.io.push.resOutEna := io.ctrlIn.resOutEna
  ctrlPop.ready := pSumMerge.valid

  io.ctrlOut.shiftRs := pSumMerge.valid
  io.ctrlOut.shiftCo := ctrlPop.lastPxCiKxyFxy & pSumMerge.valid
  io.ctrlOut.lastPxCiKxyFx := Delay(ctrlPop.lastPxCiKxyFx, 3)
  io.ctrlOut.lastPxCiKxyFxy := Delay(ctrlPop.lastPxCiKxyFxy, 3)
  io.ctrlOut.opMode := Delay(ctrlPop.opMode, 3)
  io.ctrlOut.mxpEna := Delay(ctrlPop.mxpEna, 3)

  io.resInput.ready := pSumMerge.valid & ctrlPop.resInEna
  io.resOutput << pSumQuant

  io.output.valid := pSumCompare.valid
  for {
    px <- 0 until pPx
    pt <- 0 until pTs
  } {
    pSumFifo(px)(pt).io.push.valid := io.input(px)(pt).valid
    pSumFifo(px)(pt).io.push.payload := io.input(px)(pt).payload

    (0 until rpCo).foreach { rp =>
      io.output.payload(px)(pt)(rp) := PriorityMux(
        io.output.payload(px).slice(0, pt).map(_(rp)).reverse :+ True,
        pSumCompare.payload(px * pTs + pt).map(_(rp)))
    }
  }
}
