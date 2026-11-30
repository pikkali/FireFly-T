import spinal.core._
import spinal.lib._

import scala.language.postfixOps

case class BinaryEngineCtrlInPort() extends Bundle {
  val nFirst = Bool()
  val engineOp = Bool()
  val startVld = Bool()
  val endOfVld = Bool()
}

case class BinaryEngineCtrlOutPort(gridNDim: Int) extends Bundle {
  val engineOp = Vec(Bool(), gridNDim)
}

case class BinaryEngine(PDim: Int = 1, tileMDim: Int = 4, gridMDim: Int = 2,
                          tileNDim: Int = 4, gridNDim: Int = 2, KDim: Int = 32) extends Component {

  require((tileMDim + tileNDim) % 4 == 0, "Sum of tileMDim and tileNDim should be multiple of 4 for Int12XAcc")
  require(KDim % 2 == 0, "KDim should be multiple of 2 for Int12XAcc")
  require(PDim >= 1 && tileMDim >= 1 && gridMDim >= 1 && tileNDim >= 1 && gridNDim >= 1 && KDim >= 1,
    "pSumWidth, PDim, tileMDim, gridMDim, tileNDim, gridNDim, and KDim should be greater than 0")

  val io = new Bundle {
    val MDimData = in(Vec(Vec(Vec(Bits(KDim bits), PDim), tileMDim), gridMDim))
    val NDimData = in(Vec(Vec(Vec(Bits(KDim bits), PDim), tileNDim), gridNDim))
    val output = Vec(master(Flow(Vec(Vec(Vec(Bits(12 bits), PDim), tileNDim), tileMDim))), gridNDim)
    val ctrlIn = in(BinaryEngineCtrlInPort())
    val ctrlOut = out(BinaryEngineCtrlOutPort(gridNDim))
    // Output (gridNDim, tileMDim, tileNDim, PDim) per cycle, iterate for gridMDim times
  }

  noIoPrefix()

  val dsp = Seq.fill(gridMDim, gridNDim, tileMDim * tileNDim / 4, PDim)(Int12XAcc())
  val dspLatency = dsp.head.head.head.head.latency

  val nFirstMatrix, engineOpMatrix, inputVldMatrix, outputVldMatrix = Seq.fill(gridMDim + gridNDim - 1)(Bool())
  val andCountMatrix = Seq.fill(gridMDim, gridNDim, tileMDim * tileNDim, PDim)(Seq.fill(2)(new AndCount(KDim / 2)))
  val andCountLatency = andCountMatrix.head.head.head.head.head.latency
  val mDataMatrix = Seq.fill(gridMDim, gridNDim)(Vec(Vec(Bits(KDim bits), PDim), tileMDim))
  val nDataMatrix = Seq.fill(gridMDim, gridNDim)(Vec(Vec(Bits(KDim bits), PDim), tileNDim))

  val dumpCnt = UpCounter(gridMDim, outputVldMatrix.take(gridMDim).orR)
  val dumpSel = (0 until gridNDim).scanLeft(dumpCnt.value) { (prev, _) => RegNext(prev) }

  for (gl <- 0 until gridMDim + gridNDim - 1) {
    if (gl == 0) {
      nFirstMatrix(gl) := Delay(io.ctrlIn.nFirst, andCountLatency, init = False)
      engineOpMatrix(gl) := Delay(io.ctrlIn.engineOp, andCountLatency + dspLatency, init = False)
      inputVldMatrix(gl) := Delay(io.ctrlIn.startVld, andCountLatency, init = False)
      outputVldMatrix(gl) := Delay(io.ctrlIn.startVld & io.ctrlIn.endOfVld, andCountLatency + dspLatency, init = False)
    } else {
      nFirstMatrix(gl) := RegNext(nFirstMatrix(gl - 1), False)
      engineOpMatrix(gl) := RegNext(engineOpMatrix(gl - 1), False)
      inputVldMatrix(gl) := RegNext(inputVldMatrix(gl - 1), False)
      outputVldMatrix(gl) := RegNext(outputVldMatrix(gl - 1), False)
    }
  }

  for (gn <- 0 until gridMDim) {
    io.output(gn).valid := outputVldMatrix.slice(gn, gn + gridMDim).orR
    io.ctrlOut.engineOp(gn) := Vec(engineOpMatrix.slice(gn, gn + gridMDim))(dumpSel(gn))
    for (gm <- 0 until gridNDim) {
      mDataMatrix(gm)(gn) := (if (gn == 0) io.MDimData(gm) else RegNext(mDataMatrix(gm)(gn - 1)))
      nDataMatrix(gm)(gn) := (if (gm == 0) io.NDimData(gn) else RegNext(nDataMatrix(gm - 1)(gn)))
      for {
        p <- 0 until PDim
        tm <- 0 until tileMDim
        tn <- 0 until tileNDim
      } {
        andCountMatrix(gm)(gn)(tm * tileNDim + tn)(p)(0).io.input := Vec(
          mDataMatrix(gm)(gn)(tm)(p).take(KDim / 2), nDataMatrix(gm)(gn)(tn)(p).take(KDim / 2))
        andCountMatrix(gm)(gn)(tm * tileNDim + tn)(p)(1).io.input := Vec(
          mDataMatrix(gm)(gn)(tm)(p).drop(KDim / 2), nDataMatrix(gm)(gn)(tn)(p).drop(KDim / 2))
        if ((tm * tileNDim + tn) % 4 == 0) {
          dsp(gm)(gn)((tm * tileNDim + tn) / 4)(p).io.sel(0).foreach(_ := inputVldMatrix(gm + gn))
          dsp(gm)(gn)((tm * tileNDim + tn) / 4)(p).io.nFirst := nFirstMatrix(gm + gn)
          dsp(gm)(gn)((tm * tileNDim + tn) / 4)(p).io.a(0) := Vec(andCountMatrix(gm)(gn).
            slice(tm * tileNDim + tn, tm * tileNDim + tn + 4).map(_(p)(0).io.output.asBits.resized))
          dsp(gm)(gn)((tm * tileNDim + tn) / 4)(p).io.b(0) := Vec(andCountMatrix(gm)(gn).
            slice(tm * tileNDim + tn, tm * tileNDim + tn + 4).map(_(p)(1).io.output.asBits.resized))
          if (gm == 0) {
            Vec.tabulate(4)(i =>
              io.output(gn).payload((tm * tileNDim + tn + i) / tileNDim)((tm * tileNDim + tn + i) % tileNDim)(p)
            ) := Vec(dsp.map(_(gn)((tm * tileNDim + tn) / 4)(p).io.sum))(dumpSel(gn))
          }
        }
      }
    }
  }
}
