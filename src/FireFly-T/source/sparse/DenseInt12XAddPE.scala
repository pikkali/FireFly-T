import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

case class DenseInt12XAddPECtrlInPort() extends Bundle {
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
}

object DenseInt12XAddPECtrlInPort {
  def apply(weightMux: WeightMuxCtrlOutPort) = {
    val ret = new DenseInt12XAddPECtrlInPort()
    ret.lastPxCiKxyFx := weightMux.lastPxCiKxyFx
    ret.lastPxCiKxyFxy := weightMux.lastPxCiKxyFxy
    ret.lastPxCiKxyFxyCo := weightMux.lastPxCiKxyFxyCo
    ret.opMode := weightMux.opMode
    ret.mxpEna := weightMux.mxpEna
    ret.resInEna := weightMux.resInEna
    ret.resOutEna := weightMux.resOutEna
    ret
  }
}

case class DenseInt12XAddPECtrlOutPort() extends Bundle {
  val lastPxCiKxyFx = Bool()
  val lastPxCiKxyFxy = Bool()
  val lastPxCiKxyFxyCo = Bool()
  val opMode = Bool()
  val mxpEna = Bool()
  val resInEna = Bool()
  val resOutEna = Bool()
}

case class DenseInt12XAddPE(workerLoad: Int, parallelWorker: Int,
                              parallelChannel: Int, parallelStage: Int) extends Component {

  require(workerLoad % 2 == 0)       // At least 2 addend per DSP
  require(parallelChannel % 4 == 0)  // Four lanes per DSP

  // input -> (data, parallelChannel, workerLoad, parallelWorker, parallelStage)
  // output -> (data, parallelChannel, parallelWorker, parallelStage)
  val io = new Bundle {
    val input = Vec(Vec(slave(Flow(Fragment(Vec(
      DataValidPair(Vec(Bits(12 bits), parallelChannel)), workerLoad)))), parallelWorker), parallelStage)
    val output = Vec(Vec(master(Flow(Vec(Bits(12 bits), parallelChannel))), parallelWorker), parallelStage)
    val ctrlIn = in(DenseInt12XAddPECtrlInPort())
    val ctrlOut = out(DenseInt12XAddPECtrlOutPort())
  }

  noIoPrefix()

  val dspCascade = workerLoad / 2
  val dspParallel = parallelChannel / 4
  val dsp = Seq.fill(parallelStage, parallelWorker, dspParallel)(Int12XAcc(dspCascade))
  val nFirst = Seq.tabulate(parallelStage, parallelWorker) { (ps, pw) =>
    RegNextWhen(!io.input(ps)(pw).last, io.input(ps)(pw).valid, False) }

  io.ctrlOut.lastPxCiKxyFx := Delay(io.ctrlIn.lastPxCiKxyFx &
    io.input.last.head.valid, dsp.last.head.head.latency)
  io.ctrlOut.lastPxCiKxyFxy := Delay(io.ctrlIn.lastPxCiKxyFxy &
    io.input.last.head.valid, dsp.last.head.head.latency)
  io.ctrlOut.lastPxCiKxyFxyCo := Delay(io.ctrlIn.lastPxCiKxyFxyCo &
    io.input.last.head.valid, dsp.last.head.head.latency)
  io.ctrlOut.opMode := Delay(io.ctrlIn.opMode, dsp.head.head.head.latency)
  io.ctrlOut.mxpEna := Delay(io.ctrlIn.mxpEna, dsp.head.head.head.latency)
  io.ctrlOut.resInEna := Delay(io.ctrlIn.resInEna, dsp.head.head.head.latency)
  io.ctrlOut.resOutEna := Delay(io.ctrlIn.resOutEna, dsp.head.head.head.latency)
  for {
    ps <- 0 until parallelStage
    pw <- 0 until parallelWorker
  } {
    io.output(ps)(pw).valid := Delay(io.input(ps)(pw).valid &
      io.input(ps)(pw).last, dsp(ps)(pw).head.latency, init = False)
    for (dp <- 0 until dspParallel) {
      dsp(ps)(pw)(dp).io.nFirst := nFirst(ps)(pw)
      Vec(io.output(ps)(pw).payload.slice(4 * dp, 4 * (dp + 1))) := dsp(ps)(pw)(dp).io.sum
      for (dc <- 0 until dspCascade) {
        dsp(ps)(pw)(dp).io.sel(dc)(0) := io.input(ps)(pw).fragment(2 * dc).vld & io.input(ps)(pw).valid
        dsp(ps)(pw)(dp).io.sel(dc)(1) := io.input(ps)(pw).fragment(2 * dc + 1).vld & io.input(ps)(pw).valid
        dsp(ps)(pw)(dp).io.a(dc) := Vec(io.input(ps)(pw).fragment(2 * dc).data.slice(4 * dp, 4 * (dp + 1)))
        dsp(ps)(pw)(dp).io.b(dc) := Vec(io.input(ps)(pw).fragment(2 * dc + 1).data.slice(4 * dp, 4 * (dp + 1)))
      }
    }
  }

}

object DenseInt12XAddPE {
  def main(args: Array[String]): Unit = {
    SpinalVerilog(DenseInt12XAddPE(
      workerLoad = 4, parallelWorker = 8, parallelChannel = 16, parallelStage = 4))
  }
}