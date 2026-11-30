/**
 * Streaming im2col buffer supporting arbitrary odd kernel shapes and tiled channels.
 * Dataflow: (fh, fw, ti, ts) -> (ts, kh, kw, ti).
 */
import spinal.core._
import MathUtils.mod
import spinal.lib._

import scala.math._
import scala.language.postfixOps
import FireFlyTLayerDefs.opType


case class Im2colDepCtrlInPort() extends Bundle {
  val lastCi = Bool()                            // ci = tCi / pPx - 1 - 1
  val lastFx = Bool()                            // fw = fwp - 1 - 1
  val lastFy = Bool()                            // fh = fhp - 1 - 1
  val pxCntBnd = UInt(2 bits)                    // px = pPx + kw - 1 - 1
}

case class Im2colIndCtrlInPort(pPx: Int) extends Bundle {
  val ciCntBnd = UInt(7 bits)                    // tCi / pPx - 1
  val kxCntBnd = UInt(2 bits)                    // kw - 1
  val kyCntBnd = UInt(2 bits)                    // kh - 1
  val fxCntBnd = UInt(7 bits)                    // fwo / pPx - 1
  val fyCntBnd = UInt(8 bits)                    // fho - 1

  val lastCo = Bool()                            // last tCo
  val opMode = Bool()                            // opMode
  val mxpEna = Bool()                            // maxPoolEna
  val resInEna = Bool()                          // residualInEna
  val resOutEna = Bool()                         // residualOutEna
  val offsetPopPtrStride = UInt(10 bits)         // fwp * tCi / pPx
  val basePopPtrStrideFxOvfl = UInt(8 bits)      // tCi + (kw - 1) * tCi / pPx
  val basePopPtrStrideFyOvfl = UInt(12 bits)     // tCi + (kw - 1) * tCi / pPx + (kh - 1) * fwp * tCi / pPx
  val tCi = UInt(8 bits)                         // tCi
  val tCiDiff = Vec(SInt(8 bits), pPx)           // (0 until pPx) * (current tCi - previous tCi)
  val emptyTrackerDecrStride = UInt(7 bits)      // 1 + fwo / pPx * (kh - 1)
}

case class Im2colCtrlInPort(pPx: Int) extends Bundle {
  val push_lastCi = Bool()                       // tCi / pPx
  val push_lastFx = Bool()                       // fwp
  val push_lastFy = Bool()                       // fhp
  val push_fullTrackerPxCntBnd = UInt(2 bits)    // pPx + kw - 1

  val ptr_ciCntBnd = UInt(7 bits)                // tCi / pPx
  val ptr_kxCntBnd = UInt(2 bits)                // kw
  val ptr_kyCntBnd = UInt(2 bits)                // kh
  val ptr_fxCntBnd = UInt(7 bits)                // fwo / pPx
  val ptr_fyCntBnd = UInt(8 bits)                // fho

  val ptr_lastCo = Bool()                        // last tCo
  val ptr_opMode = Bool()                        // opMode
  val ptr_mxpEna = Bool()                        // maxPoolEna
  val ptr_resInEna = Bool()                      // residualInEna
  val ptr_resOutEna = Bool()                     // residualOutEna
  val ptr_offsetPopPtrStride = UInt(10 bits)     // fwp * tCi / pPx
  val ptr_basePopPtrStrideFxOvfl = UInt(8 bits)  // tCi + (kw - 1) * tCi / pPx
  val ptr_basePopPtrStrideFyOvfl = UInt(12 bits) // tCi + (kw - 1) * tCi / pPx + (kh - 1) * fwp * tCi / pPx
  val ptr_tCi = UInt(8 bits)                     // tCi
  val ptr_tCiDiff = Vec(SInt(8 bits), pPx)       // (0 until pPx) * (current tCi - previous tCi)
  val ptr_emptyTrackerDecrStride = UInt(7 bits)  // 1 + fwo / pPx * (kh - 1)
}

object Im2colCtrlInPort {
  def apply(depCtrlIn: Im2colDepCtrlInPort,
            indCtrlIn: Im2colIndCtrlInPort): Im2colCtrlInPort = {
    val ctrlIn = Im2colCtrlInPort(indCtrlIn.pPx)
    ctrlIn.push_lastCi := depCtrlIn.lastCi
    ctrlIn.push_lastFx := depCtrlIn.lastFx
    ctrlIn.push_lastFy := depCtrlIn.lastFy
    ctrlIn.push_fullTrackerPxCntBnd := depCtrlIn.pxCntBnd
    ctrlIn.ptr_ciCntBnd := indCtrlIn.ciCntBnd
    ctrlIn.ptr_kxCntBnd := indCtrlIn.kxCntBnd
    ctrlIn.ptr_kyCntBnd := indCtrlIn.kyCntBnd
    ctrlIn.ptr_fxCntBnd := indCtrlIn.fxCntBnd
    ctrlIn.ptr_fyCntBnd := indCtrlIn.fyCntBnd
    ctrlIn.ptr_lastCo := indCtrlIn.lastCo
    ctrlIn.ptr_opMode := indCtrlIn.opMode
    ctrlIn.ptr_mxpEna := indCtrlIn.mxpEna
    ctrlIn.ptr_resInEna := indCtrlIn.resInEna
    ctrlIn.ptr_resOutEna := indCtrlIn.resOutEna
    ctrlIn.ptr_offsetPopPtrStride := indCtrlIn.offsetPopPtrStride
    ctrlIn.ptr_basePopPtrStrideFxOvfl := indCtrlIn.basePopPtrStrideFxOvfl
    ctrlIn.ptr_basePopPtrStrideFyOvfl := indCtrlIn.basePopPtrStrideFyOvfl
    ctrlIn.ptr_tCi := indCtrlIn.tCi
    ctrlIn.ptr_tCiDiff := indCtrlIn.tCiDiff
    ctrlIn.ptr_emptyTrackerDecrStride := indCtrlIn.emptyTrackerDecrStride
    ctrlIn
  }
  def apply(padDepCtrlOut: Im2colPaddingDepCtrlOutPort,
            indCtrlIn: Im2colIndCtrlInPort): Im2colCtrlInPort = {
    val depCtrlIn = Im2colDepCtrlInPort()
    depCtrlIn.lastCi := padDepCtrlOut.lastCi
    depCtrlIn.lastFx := padDepCtrlOut.lastFx
    depCtrlIn.lastFy := padDepCtrlOut.lastFy
    depCtrlIn.pxCntBnd := padDepCtrlOut.pxCntBnd
    apply(depCtrlIn, indCtrlIn)
  }
  def apply(padCtrlOut: Im2colPaddingCtrlOutPort,
            indCtrlIn: Im2colIndCtrlInPort): Im2colCtrlInPort = {
    val depCtrlIn = Im2colDepCtrlInPort()
    depCtrlIn.lastCi := padCtrlOut.lastCi
    depCtrlIn.lastFx := padCtrlOut.lastFx
    depCtrlIn.lastFy := padCtrlOut.lastFy
    depCtrlIn.pxCntBnd := padCtrlOut.pxCntBnd
    apply(depCtrlIn, indCtrlIn)
  }
}

case class Im2colIndCtrlOutPort() extends Bundle {
  val shift = Bool()
}

object Im2colIndCtrlOutPort {
  def apply(im2colCtrlOutPort: Im2colCtrlOutPort) = {
    val ret = new Im2colIndCtrlOutPort()
    ret.shift := im2colCtrlOutPort.ptr_cntShift
    ret
  }
}

case class Im2colDepCtrlOutPort() extends Bundle {
  val pop_opMode = Bool()
  val pop_mxpEna = Bool()
  val pop_resInEna = Bool()
  val pop_resOutEna = Bool()
  val pop_opMask = Bits(4 bits)

  val pop_lastFxy = Bool()
  val pop_lastPxCiKxy = Bool()
  val pop_lastPxCiKxyFx = Bool()
  val pop_lastPxCiKxyFxy = Bool()
  val pop_lastPxCiKxyFxyCo = Bool()

  val pop_convFullTrackerDecrCond = Bool()
  val pop_attnQFullTrackerDecrCond = Bool()
  val pop_attnKFullTrackerDecrCond = Bool()
  val pop_attnVFullTrackerDecrCond = Bool()
  val pop_resInEmptyTrackerDecrCond = Bool()
  val pop_resOutFullTrackerDecrCond = Bool()
}

case class Im2colCtrlOutPort() extends Bundle {
  val ptr_cntShift = Bool()

  val pop_opMode = Bool()
  val pop_mxpEna = Bool()
  val pop_resInEna = Bool()
  val pop_resOutEna = Bool()
  val pop_opMask = Bits(4 bits)

  val pop_lastFxy = Bool()
  val pop_lastPxCiKxy = Bool()
  val pop_lastPxCiKxyFx = Bool()
  val pop_lastPxCiKxyFxy = Bool()
  val pop_lastPxCiKxyFxyCo = Bool()

  val pop_convFullTrackerDecrCond = Bool()
  val pop_attnQFullTrackerDecrCond = Bool()
  val pop_attnKFullTrackerDecrCond = Bool()
  val pop_attnVFullTrackerDecrCond = Bool()
  val pop_resInEmptyTrackerDecrCond = Bool()
  val pop_resOutFullTrackerDecrCond = Bool()
}

/**
 * Fully redesigned allowing improved timing closure.
 * @param depth The depth of fifo
 */
case class Im2col(val pCi: Int, val pTs: Int, val pPx: Int,
                    val tCo: Int, val tCi: Int, val fwp: Int,
                    val fhp: Int, val kw: Int, val kh: Int,
                    val op: Int, val mp: Int, val ri: Int,
                    val ro: Int, val depth: Int) extends Component {

  val fwo = fwp - (kw - 1)
  val fho = fhp - (kh - 1)
  require(isPow2(depth) && pCi > 0 && pTs > 0 && pPx > 0 && tCi > 0)
  require(fwp > 0 && fhp > 0 && fwo > 0 && fho > 0 && kw > 0 && kh > 0)
  require(tCi % pPx == 0, "Currently only support tCi % pPx == 0.")
  require(isPow2(pPx) && pPx >= 2, "Currently only support pPx as power of 2 and larger than 2.")

  // input  <-> (fn, tCo, fhp, fwp, tCi / pPx, pPx * pTs * pCi)
  // output <-> (fn, tCo, fho, fwo / pPx, kh, kw, tCi, pPx * pTs * pCi)
  val io = new Bundle {
    val push = slave(Stream(Vec(Vec(Bits(pCi bits), pTs), pPx)))
    val pop = master(Stream(Vec(Vec(Bits(pCi bits), pTs), pPx)))
    val ctrlIn = in(Im2colCtrlInPort(pPx))
    val ctrlOut = out(Im2colCtrlOutPort())
  }

  import io.ctrlIn._
  import io.ctrlOut._


  val ramDepth = depth
  val ptrDepth = depth * 2

  val ramPop = cloneOf(io.pop)

  val logic = new Area {
    val ram = Seq.fill(pPx)(Mem(Vec(Bits(pCi bits), pTs), ramDepth))

    val pushShift = new Area {
      val pushGen = Stream(Vec(Vec(Bits(pCi bits), pTs), pPx))
      val pushGenM2S = pushGen.m2sPipe()

      val pxCnt = UpCounter(pPx, push_lastCi & io.push.fire)

      val fullTrackerPxCntDefault = UpCounter(pPx)
      val fullTrackerPxCntFirst = DynBndUpCounter(push_fullTrackerPxCntBnd) initUpperBound(pPx + kw - 1 - 1)
      val firstPush = RegInit(True).clearWhen(fullTrackerPxCntFirst.willOverflow).setWhen(push_lastFx & push_lastCi & io.push.fire)
      val nFirstPush = RegInit(False).setWhen(fullTrackerPxCntFirst.willOverflow).clearWhen(push_lastFx & push_lastCi & io.push.fire)
      fullTrackerPxCntDefault.willEnable := push_lastCi & io.push.fire & nFirstPush
      fullTrackerPxCntFirst.willEnable := push_lastCi & io.push.fire & firstPush
      fullTrackerPxCntFirst.willShift := push_lastFy & fullTrackerPxCntFirst.willOverflowIfEna

      pxCnt.willClearIfEna := push_lastFx// && push_lastCi
      pushGen.arbitrationFrom(io.push)
      pushGen.payload := Vec(io.push.payload.transpose.    // (pTs, pPx, pCi)
        map(_.map(_.asBools).transpose.                    // (pTs, pCi, pPx)
          map(_.asBits.rotateLeft(pxCnt).asBools).         // (pTs, pCi, pPx)
          transpose.map(_.asBits)).transpose.map(Vec(_)))  // (pPx, pTs, pCi)
    }

    val ptr = new Area{
      val doPush, doPop = Bool()
      val nFull, nEmpty = Bool()
      val pushPtr = UpCounter(depth, doPush)
      val popPtr = Vec((0 until pPx).map(p => RegInit(U(p * tCi / pPx, log2Up(depth) bits))))
      val basePopPtr = Vec((0 until pPx).map(p => RegInit(U(p * tCi / pPx, log2Up(depth) bits))))
      val offsetPopPtr = RegInit(U(0, log2Up(depth) bits))

      val pxCnt = UpCounter(pPx, doPop) init 1
      val ciCnt = DynBndUpCounter(ptr_ciCntBnd, pxCnt.willOverflow) initUpperBound(tCi / pPx - 1)
      val kxCnt = DynBndUpCounter(ptr_kxCntBnd, ciCnt.willOverflow) initUpperBound(kw - 1)
      val kyCnt = DynBndUpCounter(ptr_kyCntBnd, kxCnt.willOverflow) initUpperBound(kh - 1)
      val fxCnt = DynBndUpCounter(ptr_fxCntBnd, kyCnt.willOverflow) initUpperBound(fwo / pPx - 1)
      val fyCnt = DynBndUpCounter(ptr_fyCntBnd, fxCnt.willOverflow) initUpperBound(fho - 1)
      ciCnt.willShift := ciCnt.willOverflowIfEna & kxCnt.willOverflowIfEna &
        kyCnt.willOverflowIfEna & fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna
      kxCnt.willShift := kxCnt.willOverflowIfEna & kyCnt.willOverflowIfEna &
        fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna
      kyCnt.willShift := kyCnt.willOverflowIfEna & fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna
      fxCnt.willShift := fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna
      fyCnt.willShift := fyCnt.willOverflowIfEna
      ptr_cntShift := ciCnt.willShift & ciCnt.willEnable


      val zeroKyPre1 = RegNextWhen(kyCnt.willOverflowIfEna, kyCnt.willEnable, True)
      val zeroKy = RegNextWhen(zeroKyPre1, pxCnt.willEnable, True)
      val lastPx = RegNextWhen(pxCnt.willOverflowIfEna, pxCnt.willEnable, False)
      val lastCi = RegNextWhen(ciCnt.willOverflowIfEna, pxCnt.willEnable, Bool(tCi == pPx))
      val lastKx = RegNextWhen(kxCnt.willOverflowIfEna, pxCnt.willEnable, Bool(kw == 1))
      val lastKy = RegNextWhen(kyCnt.willOverflowIfEna, pxCnt.willEnable, Bool(kh == 1))
      val lastFx = RegNextWhen(fxCnt.willOverflowIfEna, pxCnt.willEnable, Bool(fwo == pPx))
      val lastFy = RegNextWhen(fyCnt.willOverflowIfEna, pxCnt.willEnable, Bool(fho == 1))
      val lastCo = RegNextWhen(RegNextWhen(ptr_lastCo, ptr_cntShift,
        Bool(tCo == 1)), pxCnt.willEnable, Bool(tCo == 1))
      val opMode = RegNextWhen(RegNextWhen(ptr_opMode, ptr_cntShift,
        Bool(op == opType("Attn"))), pxCnt.willEnable, Bool(op == opType("Attn")))
      val mxpEna = RegNextWhen(RegNextWhen(ptr_mxpEna, ptr_cntShift,
        Bool(mp == 1)), pxCnt.willEnable, Bool(mp == 1))
      val resInEna = RegNextWhen(RegNextWhen(ptr_resInEna, ptr_cntShift,
        Bool(ri == 1)), pxCnt.willEnable, Bool(ri == 1))
      val resOutEna = RegNextWhen(RegNextWhen(ptr_resOutEna, ptr_cntShift,
        Bool(ro == 1)), pxCnt.willEnable, Bool(ro == 1))

      val lastFxFy = RegNextWhen(fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna,
        pxCnt.willEnable, Bool(fwo == pPx && fho == 1))
      val lastPxCiKx = RegNextWhen(pxCnt.willOverflowIfEna &
        ciCnt.willOverflowIfEna & kxCnt.willOverflowIfEna, pxCnt.willEnable, False)
      val lastPxCiKxy = RegNextWhen(pxCnt.willOverflowIfEna & ciCnt.willOverflowIfEna &
        kxCnt.willOverflowIfEna & kyCnt.willOverflowIfEna, pxCnt.willEnable, False)
      val emptyTrackerDecrStride = RegNextWhen(ptr_emptyTrackerDecrStride,
        pxCnt.willEnable, U(1 + (fwo / pPx) * (kh - 1)))

      when (kxCnt.willOverflow) {
        offsetPopPtr := (offsetPopPtr + ptr_offsetPopPtrStride).resized
        when (kyCnt.willOverflowIfEna) {
          offsetPopPtr := 0 } }

      val basePopPtrStride = cloneOf(ptr_basePopPtrStrideFyOvfl)
      when (fxCnt.willOverflowIfEna) {
        basePopPtrStride := ptr_basePopPtrStrideFxOvfl.resized
        when (fyCnt.willOverflowIfEna) {
          basePopPtrStride := ptr_basePopPtrStrideFyOvfl }
      } otherwise {
        basePopPtrStride := ptr_tCi.resized }

      (0 until pPx).foreach { p =>
        when (kyCnt.willOverflow) {
          basePopPtr(p) := (basePopPtr(p) + basePopPtrStride).resized
          when (fxCnt.willOverflowIfEna & fyCnt.willOverflowIfEna) {
            basePopPtr(p) := ((basePopPtr(p) + basePopPtrStride).asSInt + ptr_tCiDiff(p)).asUInt.resized } }

        when (doPop) {
          popPtr(p) := popPtr(mod(p - 1, pPx)) + lastPx.asUInt
          when (lastPx & lastCi) {
            popPtr(p) := popPtr(mod(p - 2, pPx)) + U(1)
            when (lastKx) {
              popPtr(p) := basePopPtr(p) + offsetPopPtr } } } }


      val initFullTrackerIncr = tCi + (fwo == pPx).toInt * (kw - 1) * tCi / pPx +
        (fwo == pPx && fho == 1).toInt * (kh - 1) * fwp * tCi / pPx
      val fullTrackerIncrStride = RegNextWhen(basePopPtrStride, doPop, U(initFullTrackerIncr, widthOf(basePopPtrStride) bits))
      val fullTrackerIncrStrideReg = Reg(UInt(widthOf(fullTrackerIncrStride) bits))

      val fullTrackerIncrCond = lastPxCiKx & Mux(lastFxFy, lastKy, zeroKy)
      val fullTrackerIncrCondReg = RegInit(False)

      val emptyTrackerIncrCondReg = RegNextWhen(Mux(pushShift.firstPush, pushShift.fullTrackerPxCntFirst.willOverflowIfEna,
        pushShift.fullTrackerPxCntDefault.willOverflowIfEna) & push_lastCi, pushShift.pushGen.ready, False)

      val arb = new Area {
        val fMax = new Area {
          val initEmptyTracker = ramDepth - 1 - (fwo / pPx * (kh - 1))
          val emptyTracker = RegInit(U(initEmptyTracker, log2Up(depth) + 1 bits))
          val emptyTrackerIncr = (doPush & emptyTrackerIncrCondReg).asUInt
          val emptyTrackerDecr = Mux(doPop & lastPxCiKxy, Mux(lastFxFy, emptyTrackerDecrStride, U(1)), U(0))
          when(doPush & emptyTrackerIncrCondReg | doPop & lastPxCiKxy) {
            emptyTracker := emptyTracker - emptyTrackerDecr + emptyTrackerIncr }

          val initFullTracker = ptrDepth - 1
          val fullTracker = RegInit(U(initFullTracker, log2Up(depth) + 1 bits))
          val fullTrackerDecr = doPush.asUInt
          val fullTrackerIncr = Mux(ramPop.fire & fullTrackerIncrCondReg, fullTrackerIncrStrideReg, U(0))
          when(doPush | ramPop.fire & fullTrackerIncrCondReg) {
            fullTracker := (fullTracker - fullTrackerDecr + fullTrackerIncr).resized }

          nEmpty := emptyTracker.msb
          nFull := fullTracker.msb
        }
      }
    }

    val push = new Area {
      pushShift.pushGenM2S.ready := ptr.nFull
      ptr.doPush := pushShift.pushGenM2S.fire
      val onRam = new Area {
        ram.zipWithIndex.foreach { case (r, i) =>
          r.write(
            address = ptr.pushPtr,
            data = pushShift.pushGenM2S.payload(i),
            enable = pushShift.pushGenM2S.fire) }
      }
    }

    val pop = new Area{
      val addressGen = Stream(Vec(UInt(log2Up(depth) bits), pPx))
      addressGen.valid := ptr.nEmpty
      addressGen.payload := ptr.popPtr
      ptr.doPop := addressGen.fire

      val sync = new Area{
        when (addressGen.ready) {
          ptr.fullTrackerIncrCondReg := ptr.fullTrackerIncrCond
          ptr.fullTrackerIncrStrideReg := ptr.fullTrackerIncrStride
        }
        AnyMemReadSync(ram, addressGen) >> ramPop

        val ramPopOpMode = RegNextWhen(ptr.opMode, addressGen.ready)
        val ramPopMxpEna = RegNextWhen(ptr.mxpEna, addressGen.ready)
        val ramPopResInEna = RegNextWhen(ptr.resInEna, addressGen.ready)
        val ramPopResOutEna = RegNextWhen(ptr.resOutEna, addressGen.ready)
        val ramPopKxCnt = RegNextWhen(ptr.kxCnt.value, addressGen.ready)
        val ramPopLastPxCi = RegNextWhen(ptr.lastPx & ptr.lastCi, addressGen.ready)
        val ramPopLastFxy = RegNextWhen(ptr.lastFxFy, addressGen.ready)
        val ramPopLastPxCiKxy = RegNextWhen(ptr.lastPxCiKxy, addressGen.ready)
        val ramPopLastPxCiKxyFx = RegNextWhen(ptr.lastPxCiKxy & ptr.lastFx, addressGen.ready)
        val ramPopLastPxCiKxyFxy = RegNextWhen(ptr.lastPxCiKxy & ptr.lastFxFy, addressGen.ready)
        val ramPopLastPxCiKxyFxyCo = RegNextWhen(ptr.lastPxCiKxy & ptr.lastFxFy & ptr.lastCo, addressGen.ready)

        val ramPopM2S = ramPop.m2sPipe()
        val ramPopM2SOpMode = RegNextWhen(ramPopOpMode, ramPop.ready)
        val ramPopM2SMxpEna = RegNextWhen(ramPopMxpEna, ramPop.ready)
        val ramPopM2SResInEna = RegNextWhen(ramPopResInEna, ramPop.ready)
        val ramPopM2SResOutEna = RegNextWhen(ramPopResOutEna, ramPop.ready)
        val ramPopM2SKxCnt = RegNextWhen(ramPopKxCnt, ramPop.ready)
        val ramPopM2SLastPxCi = RegNextWhen(ramPopLastPxCi, ramPop.ready)
        val ramPopM2SLastFxy = RegNextWhen(ramPopLastFxy, ramPop.ready)
        val ramPopM2SLastPxCiKxy = RegNextWhen(ramPopLastPxCiKxy, ramPop.ready)
        val ramPopM2SLastPxCiKxyFx = RegNextWhen(ramPopLastPxCiKxyFx, ramPop.ready)
        val ramPopM2SLastPxCiKxyFxy = RegNextWhen(ramPopLastPxCiKxyFxy, ramPop.ready)
        val ramPopM2SLastPxCiKxyFxyCo = RegNextWhen(ramPopLastPxCiKxyFxyCo, ramPop.ready)
        val ramPopM2SAttnOp = RegInit(B"001")
        val ramPopM2SOpMask = ((ramPopM2SOpMode #* 3) & ramPopM2SAttnOp) ## !ramPopM2SOpMode
        when(ramPopM2S.fire & ramPopM2SLastPxCiKxyFxy & ramPopM2SOpMode) {
          ramPopM2SAttnOp := ramPopM2SAttnOp.rotateLeft(1)
        }

        val popShift = new Area {
          val popGen = Stream(Vec(Vec(Bits(pCi bits), pTs), pPx))
          val popGenM2S = popGen.m2sPipe()

          val shiftCnt = UpCounter(pPx, popGen.fire)
          when (shiftCnt.willEnable & ramPopM2SLastPxCi) {
            shiftCnt := ramPopM2SKxCnt.resized }

          popGen.arbitrationFrom(ramPopM2S)
          popGen.payload := Vec(ramPopM2S.payload.transpose.        // (pTs, pPx, pCi)
            map(_.map(_.asBools).transpose.                         // (pTs, pCi, pPx)
              map(_.asBits.rotateRight(shiftCnt).asBools).          // (pTs, pCi, pPx)
              transpose.map(_.asBits)).transpose.map(Vec(_)))       // (pPx, pTs, pCi)
        }
        popShift.popGenM2S >> io.pop
        // io.ctrlOut
        pop_opMode := RegNextWhen(ramPopM2SOpMode, ramPopM2S.ready)
        pop_mxpEna := RegNextWhen(ramPopM2SMxpEna, ramPopM2S.ready)
        pop_resInEna := RegNextWhen(ramPopM2SResInEna, ramPopM2S.ready)
        pop_resOutEna := RegNextWhen(ramPopM2SResOutEna, ramPopM2S.ready)
        pop_opMask := RegNextWhen(ramPopM2SOpMask, ramPopM2S.ready)

        pop_lastFxy := RegNextWhen(ramPopM2SLastFxy, ramPopM2S.ready)
        pop_lastPxCiKxy := RegNextWhen(ramPopM2SLastPxCiKxy, ramPopM2S.ready)
        pop_lastPxCiKxyFx := RegNextWhen(ramPopM2SLastPxCiKxyFx, ramPopM2S.ready)
        pop_lastPxCiKxyFxy := RegNextWhen(ramPopM2SLastPxCiKxyFxy, ramPopM2S.ready)
        pop_lastPxCiKxyFxyCo := RegNextWhen(ramPopM2SLastPxCiKxyFxyCo, ramPopM2S.ready)

        val ramPopM2SMxpRow = RegInit(False)
        val ramPopM2SMxpCol = RegInit(False)
        when (ramPopM2S.fire & ramPopM2SMxpEna) {
          when (ramPopM2SLastPxCiKxyFx) {
            ramPopM2SMxpRow := !ramPopM2SMxpRow }
          when (ramPopM2SLastPxCiKxy) {
            ramPopM2SMxpCol := !ramPopM2SMxpCol }
        }
        pop_convFullTrackerDecrCond := RegNextWhen(ramPopM2SLastPxCiKxy &
          ((ramPopM2SMxpRow & ramPopM2SMxpCol) | !ramPopM2SMxpEna) & ramPopM2SOpMask(0), ramPopM2S.ready)
        pop_attnKFullTrackerDecrCond := RegNextWhen(ramPopM2SLastPxCiKxyFx &
          (ramPopM2SMxpRow | !ramPopM2SMxpEna) & ramPopM2SOpMask(1), ramPopM2S.ready)
        pop_attnQFullTrackerDecrCond := RegNextWhen(ramPopM2SLastPxCiKxyFx &
          (ramPopM2SMxpRow | !ramPopM2SMxpEna) & ramPopM2SOpMask(2), ramPopM2S.ready)
        pop_attnVFullTrackerDecrCond := RegNextWhen(ramPopM2SLastPxCiKxyFx &
          (ramPopM2SMxpRow | !ramPopM2SMxpEna) & ramPopM2SOpMask(3), ramPopM2S.ready)
        pop_resInEmptyTrackerDecrCond := RegNextWhen(ramPopM2SLastPxCiKxy &
          ramPopM2SResInEna, ramPopM2S.ready)
        pop_resOutFullTrackerDecrCond := RegNextWhen(ramPopM2SLastPxCiKxy &
          ramPopM2SResOutEna, ramPopM2S.ready)
      }
    }
  }
}