/**
 * Pixel-level zero-padding stage for streaming feature maps.
 */
import spinal.core._
import MathUtils.mod
import spinal.lib._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.language.postfixOps

case class Im2colPaddingCtrlInPort() extends Bundle {
  val ciCntBnd = UInt(7 bits)      // tCi / pPx
  val fxCntBnd = UInt(8 bits)      // fwi
  val fyCntBnd = UInt(8 bits)      // fhi

  val leftBnd = UInt(1 bits)       // (kw - 1) / 2
  val rightBnd = UInt(8 bits)      // fwi + (kw - 1) / 2 - 1
  val upBnd = UInt(1 bits)         // (kh - 1) / 2
  val downBnd = UInt(8 bits)       // fhi + (kh - 1) / 2 - 1

  val pxCntBnd = UInt(2 bits)      // (pPx - 1) + (kw - 1)

  val paddingNEmpty = Bool()
  val im2colNEmpty = Bool()
}

case class Im2colPaddingIndCtrlOutPort() extends Bundle {
  val shift = Bool()
}

object Im2colPaddingIndCtrlOutPort {
  def apply(im2colPaddingCtrlOutPort: Im2colPaddingCtrlOutPort) = {
    val ret = new Im2colPaddingIndCtrlOutPort()
    ret.shift := im2colPaddingCtrlOutPort.shift
    ret
  }
}

case class Im2colPaddingDepCtrlOutPort() extends Bundle {
  val lastCi = Bool()
  val lastFx = Bool()
  val lastFy = Bool()

  val pxCntBnd = UInt(2 bits)
}

object Im2colPaddingDepCtrlOutPort {
  def apply(im2colPaddingCtrlOutPort: Im2colPaddingCtrlOutPort) = {
    val ret = new Im2colPaddingDepCtrlOutPort()
    ret.lastCi := im2colPaddingCtrlOutPort.lastCi
    ret.lastFx := im2colPaddingCtrlOutPort.lastFx
    ret.lastFy := im2colPaddingCtrlOutPort.lastFy
    ret.pxCntBnd := im2colPaddingCtrlOutPort.pxCntBnd
    ret
  }
}

case class Im2colPaddingCtrlOutPort() extends Bundle {
  val shift = Bool()

  val lastCi = Bool()
  val lastFx = Bool()
  val lastFy = Bool()

  val pxCntBnd = UInt(2 bits)
}

/**
 * Padding FMap only in pixel-level (Advance 2 cycle)
 */
case class Im2colPadding(val axiDataWidth: Int, val pCi: Int,
                           val pTs: Int, val pPx: Int, val tCi: Int,
                           val tCo: Int, val fwp: Int, val fhp: Int,
                           val kw: Int, val kh: Int) extends Component {

  require(pCi > 0 && pTs > 0 && pPx > 0 && tCi > 0 && tCo > 0 && fwp > 0 && fhp > 0 && kw > 0 && kh > 0)
  require(tCi % pPx == 0 && kw % 2 == 1 && kh % 2 == 1 && fhp * fwp * tCi / pPx > 2)

  // input <-> (fn, tCo, fhi, fwi, tCi / pPx, pPx * pTs * pCi)
  val io = new Bundle {
    val input = slave(Axi4Stream(Axi4StreamConfig(
      dataWidth = axiDataWidth / 8, useKeep = true, useLast = true)))
    val output = master(Stream(Vec(Vec(Bits(pCi bits), pTs), pPx)))
    val ctrlIn = in(Im2colPaddingCtrlInPort())
    val ctrlOut = out(Im2colPaddingCtrlOutPort())
  }

  import io.ctrlIn._
  import io.ctrlOut._

  noIoPrefix()


  val input, output = cloneOf(io.output)
  val zero = cloneOf(io.output.payload).getZero

  val Seq(initCi, initFx, initFy, _, _) = (0 until 3).map(i =>
    DynamicIndexLocator(i, Seq(tCi / pPx, fwp, fhp, tCo))).transpose

  // Advance 2 cycle
  val ciCnt = DynBndUpCounter(ciCntBnd, output.fire) init(initCi(2), tCi / pPx - 1)
  val fxCnt = DynBndUpCounter(fxCntBnd, ciCnt.willOverflow) init(initFx(2), fwp - 1)
  val fyCnt = DynBndUpCounter(fyCntBnd, fxCnt.willOverflow) init(initFy(2), fhp - 1)
  ciCnt.willShift := ciCnt.willOverflowIfEna & fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna
  fxCnt.willShift := fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna
  fyCnt.willShift := fyCnt.willOverflowIfEna
  shift := fyCnt.willOverflow

  lastCi := HistoryInit(ciCnt.willOverflowIfEna, 3, ciCnt.willEnable,
    init = initCi.init.reverse.map(ci => Bool(ci == tCi / pPx - 1))).last
  lastFx := HistoryInit(fxCnt.willOverflowIfEna, 3, ciCnt.willEnable,
    init = initFx.init.reverse.map(fx => Bool(fx == fwp - 1))).last
  lastFy := HistoryInit(fyCnt.willOverflowIfEna, 3, ciCnt.willEnable,
    init = initFy.init.reverse.map(fy => Bool(fy == fhp - 1))).last

  // Advance 1 cycle
  val fxValid = RegNextWhen(fxCnt >= leftBnd & fxCnt <= rightBnd, ciCnt.willEnable,
    Bool(initFx(1) >= (kw - 1) / 2 && initFx(1) <= fwp - (kw - 1) / 2 - 1))
  val fyValid = RegNextWhen(fyCnt >= upBnd & fyCnt <= downBnd, ciCnt.willEnable,
    Bool(initFy(1) >= (kh - 1) / 2 && initFy(1) <= fhp - (kh - 1) / 2 - 1))

  // Advance 0 cycle
  val fxyValid = RegNextWhen(fxValid & fyValid, ciCnt.willEnable,
    Bool(initFx(0) >= (kw - 1) / 2 && initFx(0) <= fwp - (kw - 1) / 2 - 1 &&
      initFy(0) >= (kh - 1) / 2 && initFy(0) <= fhp - (kh - 1) / 2 - 1))

  val pxCntBndPre1 = RegNextWhen(io.ctrlIn.pxCntBnd, ciCnt.willEnable, U(pPx + kw - 1 - 1))
  io.ctrlOut.pxCntBnd := RegNextWhen(pxCntBndPre1, ciCnt.willEnable, U(pPx + kw - 1 - 1))

  output.valid := (!fxyValid | input.valid) & ((paddingNEmpty & im2colNEmpty) | !ciCnt.willShift)
  output.payload := Mux(fxyValid, input.payload, zero)
  input.ready := fxyValid & ((paddingNEmpty & im2colNEmpty) | !ciCnt.willShift) & output.ready

  input.arbitrationFrom(io.input)
  input.payload.assignFromBits(io.input.payload.data)
  output >> io.output
}