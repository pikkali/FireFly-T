import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.util.Random
import scala.language.postfixOps
import FireFlyTLayerDefs._


case class FireFlyTParamInput(axiDataWidth: Int, biasWidth: Int, threshWidth: Int,
                              weightWidth: Int, pWw: Int, pTr: Int, pCi: Int,
                              initWeightTCo: Int, initNeuronTCo: Int) extends Component {

  assert(pTr * (biasWidth + threshWidth) == axiDataWidth)
  assert(pWw * pCi * weightWidth == axiDataWidth)

  val io = new Bundle {
    val paramInput = slave(Axi4Stream(Axi4StreamConfig(
      dataWidth = axiDataWidth / 8, useKeep = true, useLast = true)))
    val neuronOutput = master(Stream(Vec(CtrlBufferNeuronPort(biasWidth, threshWidth), pTr)))
    val weightOutput = master(Stream(Vec(Vec(Bits(weightWidth bits), pCi), pWw)))
  }

  noIoPrefix()

  val selNeuron = RegInit(Bool(initWeightTCo >= initNeuronTCo))

  val initCnt = initWeightTCo != initNeuronTCo generate
    UpCounter(abs(initWeightTCo - initNeuronTCo), io.paramInput.lastFire)
  val initState = initWeightTCo != initNeuronTCo generate RegInit(True)
  when (io.paramInput.lastFire) {
    if (initWeightTCo != initNeuronTCo) {
      when (!initState) {
        selNeuron := !selNeuron
      }
      when (initCnt.willOverflowIfEna) {
        initState.clear()
      }
    } else {
      selNeuron := !selNeuron
    }
  }

  io.neuronOutput.valid := io.paramInput.valid & selNeuron
  io.neuronOutput.payload.assignFromBits(io.paramInput.payload.data)

  io.weightOutput.valid := io.paramInput.valid & !selNeuron
  io.weightOutput.payload.assignFromBits(io.paramInput.payload.data)

  io.paramInput.ready := Mux(selNeuron, io.neuronOutput.ready, io.weightOutput.ready)
}