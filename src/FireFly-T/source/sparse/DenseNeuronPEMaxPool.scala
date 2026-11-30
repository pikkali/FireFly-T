/**
 * Streaming 2x2 max-pooling and output-channel routing stage following DenseNeuronPE.
 */
import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

case class DenseNeuronPEMaxPoolCtrlInPort() extends Bundle {
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
}

object DenseNeuronPEMaxPoolCtrlInPort {
  def apply(denseNeuronPECtrlOutPort: DenseNeuronPECtrlOutPort) = {
    val ret = new DenseNeuronPEMaxPoolCtrlInPort()
    ret.lastPxCiKxyFx := denseNeuronPECtrlOutPort.lastPxCiKxyFx
    ret.lastPxCiKxyFxy := denseNeuronPECtrlOutPort.lastPxCiKxyFxy
    ret.opMode := denseNeuronPECtrlOutPort.opMode
    ret.mxpEna := denseNeuronPECtrlOutPort.mxpEna
    ret
  }
}

case class DenseNeuronPEMaxPoolCtrlOutPort() extends Bundle {
  // 0001 -> Conv, 0010 -> AttnK, 0100 -> AttnQ, 1000 -> AttnV
  val opMask = Bits(4 bits)
}

case class DenseNeuronPEMaxPool(val rpCo: Int = 4, val rtCo: Int = 16,
                                val pTs: Int = 4, val pPx: Int = 2,
                                val depth: Int = 4096) extends Component {

  require(pPx == 2)

  // input <-> (fn, tCo, fhi, fwi, tCi / pPx, pPx * pTs * pCi)
  val io = new Bundle {
    val push = slave(Flow(Vec(Vec(Bits(rpCo bits), pTs), pPx)))
    val pop = master(Stream(Vec(Vec(Bits(rpCo bits), pTs), pPx)))
    val ctrlIn = in(DenseNeuronPEMaxPoolCtrlInPort())
    val ctrlOut = out(DenseNeuronPEMaxPoolCtrlOutPort())
  }

  import io.ctrlIn._
  import io.ctrlOut._

  noIoPrefix()


  // 2(w)x4(t)x4(c) -> 4(t)x4(c)
  val mergeRow = RegInit(False)
  val bufferCh = RegInit(True)
  val byPass = Flow(Vec(Vec(Bits(rpCo bits), pTs), pPx))
  val rowFifoPush = Flow(Vec(Bits(rpCo bits), pTs))
  val chFifoPush = Flow(Vec(Bits(rpCo bits), pTs))
  val rowFifo = StreamFifo(rowFifoPush.payloadType, depth, forFMax = true)
  val rowFifoPop = rowFifo.io.pop.m2sPipe()

  // Bypass Stage(push or: 1 + (push + pop): 2 + popM2S: 1 + pop or: 1)
  byPass.valid := io.push.valid & !mxpEna
  byPass.payload := io.push.payload
  val attnOp = RegInit(B"001")
  when (io.push.valid & io.ctrlIn.lastPxCiKxyFxy & io.ctrlIn.opMode) {
    attnOp := attnOp.rotateLeft(1) }
  io.ctrlOut.opMask := RegNext(((io.ctrlIn.opMode #* 3) & attnOp) ## !io.ctrlIn.opMode)

  // Row Fifo Push Stage
  rowFifoPush.valid := RegNext(io.push.valid & mxpEna & !mergeRow, False)
  rowFifoPush.payload := RegNext(io.push.payload(0) | io.push.payload(1))
  rowFifo.io.push.valid := rowFifoPush.valid
  rowFifo.io.push.payload := rowFifoPush.payload
  when (io.push.valid & mxpEna & io.ctrlIn.lastPxCiKxyFx) {
    mergeRow := !mergeRow
  }

  // Row Fifo Pop Stage
  rowFifoPop.ready := mergeRow & io.push.valid
  chFifoPush.valid := RegNext(io.push.valid & mergeRow & bufferCh, False)
  chFifoPush.payload := RegNext(io.push.payload(0) | io.push.payload(1) | rowFifoPop.payload)

  // Channel Fifo
  val chFifo = StreamFifo(chFifoPush.payloadType, rtCo, forFMax = true)
  val chFifoPop = chFifo.io.pop.m2sPipe()
  chFifoPop.ready := io.push.valid & mergeRow & !bufferCh
  chFifo.io.push.valid := chFifoPush.valid
  chFifo.io.push.payload := chFifoPush.payload
  val rtCnt = UpCounter(rtCo, io.push.valid & mergeRow)
  when (rtCnt.willOverflow) {
    bufferCh := !bufferCh
  }

  io.pop.valid := RegNext(byPass.valid | chFifoPop.ready, False)
  io.pop.payload(0) := RegNext(Mux(byPass.valid, byPass.payload(0), chFifoPop.payload))
  io.pop.payload(1) := RegNext(Mux(byPass.valid,
    byPass.payload(1), io.push.payload(0) | io.push.payload(1) | rowFifoPop.payload))

}