import spinal.core._
import spinal.lib._
import spinal.lib.fsm._

import scala.math._
import scala.language.postfixOps
import FireFlyTLayerDefs._

case class CtrlBufferInPort() extends Bundle {
  val padding = Im2colPaddingIndCtrlOutPort()
  val im2col = Im2colIndCtrlOutPort()
  val neuron = DenseNeuronPEIndCtrlOutPort()
  val neuronEmptyTrackerDecr = Bool()
}

object CtrlBufferInPort {
  def apply(padding: Im2colPaddingIndCtrlOutPort,
            im2col: Im2colIndCtrlOutPort,
            neuron: DenseNeuronPEIndCtrlOutPort,
            neuronEmptyTrackerDecr: Bool) = {
    val ret = new CtrlBufferInPort()
    ret.padding := padding
    ret.im2col := im2col
    ret.neuron := neuron
    ret.neuronEmptyTrackerDecr := neuronEmptyTrackerDecr
    ret
  }
  def apply(padding: Im2colPaddingCtrlOutPort,
            im2col: Im2colCtrlOutPort,
            neuron: DenseNeuronPECtrlOutPort,
            neuronEmptyTrackerDecr: Bool) = {
    val ret = new CtrlBufferInPort()
    ret.padding := Im2colPaddingIndCtrlOutPort(padding)
    ret.im2col := Im2colIndCtrlOutPort(im2col)
    ret.neuron := DenseNeuronPEIndCtrlOutPort(neuron)
    ret.neuronEmptyTrackerDecr := neuronEmptyTrackerDecr
    ret
  }
}

case class CtrlBufferOutPort(pPx: Int, biasWidth: Int,
                             threshWidth: Int, readBatch: Int) extends Bundle {
  val padding = Im2colPaddingCtrlInPort()
  val im2col = Im2colIndCtrlInPort(pPx)
  val neuron = DenseNeuronPEIndCtrlInPort(biasWidth, threshWidth, readBatch)
  val neuronNEmpty = Bool()
}

case class CtrlFMapParamPort(coWidth: Int, ciWidth: Int,
                             kxWidth: Int, kyWidth: Int,
                             fxWidth: Int, fyWidth: Int,
                             fxpMulCiWidth: Int) extends Bundle {
  val co = UInt(coWidth bits)
  val ci = UInt(ciWidth bits)
  val kx = UInt(kxWidth bits)
  val ky = UInt(kyWidth bits)
  val fx = UInt(fxWidth bits)
  val fy = UInt(fyWidth bits)
  val fxpMulCi = UInt(fxpMulCiWidth bits)
  val op = Bool()
  val mp = Bool()
  val ri = Bool()
  val ro = Bool()
}

object CtrlFMapParamPort {
  def apply(co: UInt, ci: UInt, kx: UInt, ky: UInt, fx: UInt,
            fy: UInt, fxpMulCi: UInt, op: Bool, mp: Bool, ri: Bool, ro: Bool) = {
    val ret = new CtrlFMapParamPort(widthOf(co), widthOf(ci),
      widthOf(kx), widthOf(ky), widthOf(fx), widthOf(fy), widthOf(fxpMulCi))
    ret.co := co
    ret.ci := ci
    ret.kx := kx
    ret.ky := ky
    ret.fx := fx
    ret.fy := fy
    ret.fxpMulCi := fxpMulCi
    ret.op := op
    ret.mp := mp
    ret.ri := ri
    ret.ro := ro
    ret
  }
}

case class CtrlBufferNeuronPort(biasWidth: Int, threshWidth: Int) extends Bundle {
  val bias = SInt(biasWidth bits)
  val thresh = SInt(threshWidth bits)
}

object CtrlBufferNeuronPort {
  def apply(bias: SInt, thresh: SInt) = {
    val ret = new CtrlBufferNeuronPort(widthOf(bias), widthOf(thresh))
    ret.bias := bias
    ret.thresh := thresh
    ret
  }
}

case class CtrlBuffer(val biasWidth: Int,
                        val threshWidth: Int,
                        val fMapParamBufferDepth: Int,
                        val neuronParamBufferDepth: Int,
                        val neuronParamDepth: Int,
                        val initBias: Seq[Int],
                        val initThresh: Seq[Int],
                        val pPx: Int,
                        val pWr: Int, val tWr: Int,
                        val pTr: Int, val tTr: Int,
                        val layer: Seq[LayerTrait]) extends Component {

  val Seq(op, mp, ri, ro, tCi, tCo, fwi, fhi, fwp, fhp, fwo, fho, kw, kh) = layer.flatMap {
    case conv: ConvLayer =>
      Seq(Seq(conv.op, conv.mp, conv.ri, conv.ro, conv.tCi, conv.tCo, conv.fwi,
        conv.fhi, conv.fwp, conv.fhp, conv.fwo, conv.fho, conv.kw, conv.kh))
    case attn: AttnLayer =>
      Seq.fill(attn.tCo * 3)(
        Seq(attn.op, attn.mp, attn.ri, attn.ro, attn.tCi, 1, attn.fwi,
          attn.fhi, attn.fwp, attn.fhp, attn.fwo, attn.fho, attn.kw, attn.kh))
    case sps: SPSLayer =>
      sps.conv.map { conv =>
        Seq(conv.op, conv.mp, conv.ri, conv.ro, conv.tCi, conv.tCo, conv.fwi,
          conv.fhi, conv.fwp, conv.fhp, conv.fwo, conv.fho, conv.kw, conv.kh) }
    case ssa: SSALayer =>
      (ssa.attn, ssa.conv).zipped.flatMap { (attn, convSeq) =>
        Seq.fill(attn.tCo * 3)(
          Seq(attn.op, attn.mp, attn.ri, attn.ro, attn.tCi, 1, attn.fwi,
            attn.fhi, attn.fwp, attn.fhp, attn.fwo, attn.fho, attn.kw, attn.kh)) ++
          convSeq.map { conv =>
            Seq(conv.op, conv.mp, conv.ri, conv.ro, conv.tCi, conv.tCo, conv.fwi,
              conv.fhi, conv.fwp, conv.fhp, conv.fwo, conv.fho, conv.kw, conv.kh)
          }
      }
  }.transpose
  val fn = tCi.length
  val isSCNN = (!layer.exists(_.isInstanceOf[SPSLayer]) && !layer.exists(_.isInstanceOf[SSALayer]))
  val isSpikingFormer = layer.length == 2 && layer.head.isInstanceOf[SPSLayer] && layer.last.isInstanceOf[SSALayer]

  // initThresh <-> (tCo.take(0, fn) * readStep, readBatch)
  require(fMapParamBufferDepth >= 2 && isPow2(fMapParamBufferDepth),
    "fMapParamBufferDepth should be power of 2 and >= 2")
  require(neuronParamBufferDepth >= 1 && isPow2(neuronParamBufferDepth),
    "neuronParamBufferDepth should be power of 2 and >= 1")
  require(fn == tCo.length && fn == fwi.length && fn == fhi.length && fn == kw.length && fn == kh.length,
    "The length of tCi, tCo, fwi, fhi, kw, kh should be the same")
  require(tCi.forall(ci => ci >= pPx) && isPow2(pPx) && pPx >= 2,
    "Currently tCi should be larger than pPx, and pPx need to be power of 2")
  require(kw.forall(w => isPow2(w + 1)) && kh.forall(h => isPow2(h + 1)),
    "Currently kx and ky need to be odd number")
  require(pTr % pWr == 0, "Currently pTr should be divisible by pWr")
  require(initBias.length == initThresh.length,
    "The readBatch should be the same for all the layers(initBias, initThresh)")
  require(isSCNN || isSpikingFormer, "The layer should be SCNN or SpikingFormer")

  val io = new Bundle {
    val neuronInput = slave(Stream(Vec(CtrlBufferNeuronPort(biasWidth, threshWidth), pTr)))
    val ctrlIn = in(CtrlBufferInPort())
    val ctrlOut = out(CtrlBufferOutPort(pPx, biasWidth, threshWidth, pWr))
  }


  noIoPrefix()

  val Seq(coWidth, ciWidth, kxWidth, kyWidth, fxWidth, fyWidth, fxpMulCiWidth) = layer.flatMap {
    case conv: ConvLayer =>
      Seq(Seq(conv.tCo, conv.tCi / pPx, (conv.kw - 1) / 2, (conv.kh - 1) / 2,
        conv.fwi / pPx, conv.fhi - 1, (conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx))
    case attn: AttnLayer =>
      Seq(Seq(1, attn.tCi / pPx, (attn.kw - 1) / 2, (attn.kh - 1) / 2,
        attn.fwi / pPx, attn.fhi - 1, (attn.fwi / 2 + (attn.kw - 1) / 2) * attn.tCi / pPx))
    case sps: SPSLayer =>
      sps.conv.map(conv =>
        Seq(
          conv.tCo, conv.tCi / pPx,
          (conv.kw - 1) / 2, (conv.kh - 1) / 2,
          conv.fwi / pPx, conv.fhi - 1,
          (conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx
        )
      )
    case ssa: SSALayer =>
      require(
        ssa.attn.forall(attn =>
          (attn.tCo, attn.tCi, attn.kw, attn.kh, attn.fwi, attn.fhi, attn.op) ==
            (ssa.attn.head.tCo, ssa.attn.head.tCi, ssa.attn.head.kw, ssa.attn.head.kh,
              ssa.attn.head.fwi, ssa.attn.head.fhi, ssa.attn.head.op)) &&
          ssa.conv.transpose.forall(convSeq =>
            convSeq.forall(conv =>
              (conv.tCo, conv.tCi, conv.kw, conv.kh, conv.fwi, conv.fhi, conv.op) ==
                (convSeq.head.tCo, convSeq.head.tCi, convSeq.head.kw, convSeq.head.kh,
                  convSeq.head.fwi, convSeq.head.fhi, convSeq.head.op))))
      ssa.block.flatMap {
        case (attn, conv) =>
          Seq(
            1, attn.tCi / pPx,
            (attn.kw - 1) / 2, (attn.kh - 1) / 2,
            attn.fwi / pPx, attn.fhi - 1,
            (attn.fwi / 2 + (attn.kw - 1) / 2) * attn.tCi / pPx
          ) +:
            conv.map(conv =>
              Seq(
                conv.tCo, conv.tCi / pPx,
                (conv.kw - 1) / 2, (conv.kh - 1) / 2,
                conv.fwi / pPx, conv.fhi - 1,
                (conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx
              )
            )
        case _ => throw new Exception("SSALayer should be composed of AttnLayer and ConvLayer")
      }
  }.transpose.map(x => log2Up(1 + x.max))

  val Seq(initCoCntPre1, initFnCntPre1) = DynamicIndexLocator(1, tCo.map(Seq(_)))
  val Seq(initCoCntPre2, initFnCntPre2) = DynamicIndexLocator(2, tCo.map(Seq(_)))
  val initFnCntPre2AndCo = initFnCntPre2 + 1

  // initBias/initThresh -> (tCo * tWr * pWr)
  // fifoStock -> (tCo * tWr * pWr / pTr, pTr) truncate to (depth, pTr)
  val start = neuronParamBufferDepth * tTr
  val end = min(tCo.sum * tTr, start + neuronParamDepth)
  val initNeuronParamFifoStock = (start until end).map(d =>
    Vec((initBias.grouped(pTr).toSeq(d), initThresh.grouped(pTr).toSeq(d)).zipped.map(
      (bias, thresh) => CtrlBufferNeuronPort(S(bias, biasWidth bits), S(thresh, threshWidth bits)))))
  val neuronParamFifo = FifoWithStock(io.neuronInput.payload, neuronParamDepth, initNeuronParamFifoStock)
  io.neuronInput >> neuronParamFifo.io.push

  // FMap Output Write Command Generate
  // length = tCo x fho x (fwo / pPx) x (pCo / pCi)
  // Weight Input Read Command Generate
  // length = tCo x kh x kw x tCi x tWw
  // Residual Input Read Command Generate
  // length = tCo x fho x (fwo / pPx) x (pCo / pRr)
  // Residual Output Write Command Generate
  // length = tCo x fho x (fwo / pPx) x (pCo / pRw)

  val fMapParamMemory = new Area {
    val initContent = layer.flatMap {
      case conv: ConvLayer =>
        Seq(CtrlFMapParamPort(
          U(conv.tCo, coWidth bits),
          U(conv.tCi / pPx, ciWidth bits),
          U((conv.kw - 1) / 2, kxWidth bits),
          U((conv.kh - 1) / 2, kyWidth bits),
          U(conv.fwi / pPx, fxWidth bits),
          U(conv.fhi - 1, fyWidth bits),
          U((conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx, fxpMulCiWidth bits),
          Bool(!(conv.op == opType("Conv"))),
          Bool(conv.mp == 1),
          Bool(conv.ri == 1),
          Bool(conv.ro == 1)
        ))
      case attn: AttnLayer =>
        Seq(CtrlFMapParamPort(
          U(1, coWidth bits),
          U(attn.tCi / pPx, ciWidth bits),
          U((attn.kw - 1) / 2, kxWidth bits),
          U((attn.kh - 1) / 2, kyWidth bits),
          U(attn.fwi / pPx, fxWidth bits),
          U(attn.fhi - 1, fyWidth bits),
          U((attn.fwi / 2 + (attn.kw - 1) / 2) * attn.tCi / pPx, fxpMulCiWidth bits),
          Bool(attn.op == opType("Attn")),
          Bool(attn.mp == 1),
          Bool(attn.ri == 1),
          Bool(attn.ro == 1)
        ))
      case sps: SPSLayer =>
        sps.conv.map(conv =>
          CtrlFMapParamPort(
            U(conv.tCo, coWidth bits),
            U(conv.tCi / pPx, ciWidth bits),
            U((conv.kw - 1) / 2, kxWidth bits),
            U((conv.kh - 1) / 2, kyWidth bits),
            U(conv.fwi / pPx, fxWidth bits),
            U(conv.fhi - 1, fyWidth bits),
            U((conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx, fxpMulCiWidth bits),
            Bool(!(conv.op == opType("Conv"))),
            Bool(conv.mp == 1),
            Bool(conv.ri == 1),
            Bool(conv.ro == 1)
          ))
      case ssa: SSALayer =>
        CtrlFMapParamPort(
          U(1, coWidth bits),
          U(ssa.attn.head.tCi / pPx, ciWidth bits),
          U((ssa.attn.head.kw - 1) / 2, kxWidth bits),
          U((ssa.attn.head.kh - 1) / 2, kyWidth bits),
          U(ssa.attn.head.fwi / pPx, fxWidth bits),
          U(ssa.attn.head.fhi - 1, fyWidth bits),
          U((ssa.attn.head.fwi / 2 + (ssa.attn.head.kw - 1) / 2) * ssa.attn.head.tCi / pPx, fxpMulCiWidth bits),
          Bool(ssa.attn.head.op == opType("Attn")),
          Bool(ssa.attn.head.mp == 1),
          Bool(ssa.attn.head.ri == 1),
          Bool(ssa.attn.head.ro == 1)
        ) +:
          ssa.conv.head.map(conv =>
            CtrlFMapParamPort(
              U(conv.tCo, coWidth bits),
              U(conv.tCi / pPx, ciWidth bits),
              U((conv.kw - 1) / 2, kxWidth bits),
              U((conv.kh - 1) / 2, kyWidth bits),
              U(conv.fwi / pPx, fxWidth bits),
              U(conv.fhi - 1, fyWidth bits),
              U((conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx, fxpMulCiWidth bits),
              Bool(!(conv.op == opType("Conv"))),
              Bool(conv.mp == 1),
              Bool(conv.ri == 1),
              Bool(conv.ro == 1)
            )
          )
      case _ => throw new Exception("Unexpected layer type")
    }
    val ram = Mem(initContent)

    // SPS: [Conv x5] -> [SSA: [Attn x1, Conv x1, [Mlp: Conv x2]]] x 8 -> HEAD: FC x1
    val depth = min(fMapParamBufferDepth + initFnCntPre2, fMapParamBufferDepth)
    val addressGen = Stream(UInt(ram.addressWidth bits))
    val Seq(initFsmState, initReadAddr, initSPSConvCnt, initSSAAttnCnt, initSSAConvCnt, initSSABlockCnt) = {
      if (isSCNN) {
        Seq(1, depth % layer.length, depth % layer.length, 0, 0, 0)
      } else {
        val spsLayer = layer.head.asInstanceOf[SPSLayer]
        val ssaLayer = layer.last.asInstanceOf[SSALayer]
        val address = fMapParamBufferDepth + initFnCntPre2
        if (address < spsLayer.conv.length) {
          Seq(1, address, address, 0, 0, 0)
        } else if (address < spsLayer.conv.length + ssaLayer.block.length *
          (ssaLayer.attn.head.tCo * 3 + ssaLayer.conv.head.length)) {
          val spsConvLength = spsLayer.conv.length
          val ssaAttnLength = ssaLayer.attn.head.tCo * 3
          val ssaConvLength = ssaLayer.conv.head.length
          val ssaAddrLength = ssaAttnLength + ssaConvLength
          val baseAddr = address - spsConvLength
          val offsetAddr = baseAddr % ssaAddrLength
          val attnAddr = min(offsetAddr, ssaAttnLength) % ssaAttnLength
          val convAddr = max(0, offsetAddr - ssaAttnLength)
          val isAttn = offsetAddr < ssaAddrLength
          val readAddr = spsConvLength + (!isAttn).toInt + convAddr
          Seq(if (isAttn) 2 else 4, readAddr, 0, attnAddr, convAddr, baseAddr / ssaAddrLength)
        } else Seq(1, 0, 0, 0, 0)
      }
    }

    val readAddr = RegInit(U(initReadAddr, ram.addressWidth bits))
    // 001 -> SPS.Conv, 010 -> SSA.Attn, 100 -> SSA.Conv
    val fsmState = if (isSCNN) B(1) else RegInit(B(initFsmState, 3 bits))
    val spsConvCnt = UpCounter(if (isSCNN) layer.length else
      layer.head.asInstanceOf[SPSLayer].conv.length, addressGen.fire & fsmState(0)) init(initSPSConvCnt)
    val ssaAttnCnt = isSpikingFormer generate UpCounter(
      layer.last.asInstanceOf[SSALayer].attn.head.tCo * 3, addressGen.fire & fsmState(1)).init(initSSAAttnCnt)
    val ssaConvCnt = isSpikingFormer generate UpCounter(
      layer.last.asInstanceOf[SSALayer].conv.head.length, addressGen.fire & fsmState(2)).init(initSSAConvCnt)
    val ssaBlockCnt = isSpikingFormer generate UpCounter(
      layer.last.asInstanceOf[SSALayer].block.length, ssaConvCnt.willOverflow).init(initSSABlockCnt)
    val ssaConvBlockCntOvflIfEna = if (isSCNN) False else RegNextWhen(fsmState(2) &
      ssaConvCnt.willOverflowIfEna & ssaBlockCnt.willOverflowIfEna, addressGen.ready)
    when (addressGen.fire) {
      when (fsmState(0)) {
        readAddr := readAddr + 1
        when (spsConvCnt.willOverflowIfEna) {
          if (isSpikingFormer) {
            fsmState := fsmState.rotateLeft(1)
          } else if (isSCNN) {
            readAddr := 0
          }
        }
      }
      if (isSpikingFormer) {
        when (fsmState(1) & ssaAttnCnt.willOverflowIfEna) {
          readAddr := readAddr + 1
          fsmState := fsmState.rotateLeft(1)
        }
        when (fsmState(2)) {
          readAddr := readAddr + 1
          when (ssaConvCnt.willOverflowIfEna) {
            when (ssaBlockCnt.willOverflowIfEna) {
              readAddr := 0
              fsmState := fsmState.rotateLeft(1)
            } otherwise {
              readAddr := layer.head.asInstanceOf[SPSLayer].conv.length
              fsmState := fsmState.rotateRight(1)
            }
          }
        }
      }
    }
    addressGen.valid := True
    addressGen.payload := readAddr
    val readArbitration = AnyMemReadSync(ram, addressGen).m2sPipe()
    val ssaConvBlockCntOvflIfEnaReadArb = if (isSCNN) False else
      RegNextWhen(ssaConvBlockCntOvflIfEna, readArbitration.ready)
  }

  val fMapParamBuffer = new Area {
    import fMapParamMemory.{readArbitration, ssaConvBlockCntOvflIfEnaReadArb}

    val depth = fMapParamBufferDepth
    val initContent = layer.flatMap {
      case conv: ConvLayer =>
        Seq(CtrlFMapParamPort(
          U(conv.tCo, coWidth bits),
          U(conv.tCi / pPx, ciWidth bits),
          U((conv.kw - 1) / 2, kxWidth bits),
          U((conv.kh - 1) / 2, kyWidth bits),
          U(conv.fwi / pPx, fxWidth bits),
          U(conv.fhi - 1, fyWidth bits),
          U((conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx, fxpMulCiWidth bits),
          Bool(!(conv.op == opType("Conv"))),
          Bool(conv.mp == 1),
          Bool(conv.ri == 1),
          Bool(conv.ro == 1)
        ))
      case attn: AttnLayer =>
        Seq(CtrlFMapParamPort(
          U(1, coWidth bits),
          U(attn.tCi / pPx, ciWidth bits),
          U((attn.kw - 1) / 2, kxWidth bits),
          U((attn.kh - 1) / 2, kyWidth bits),
          U(attn.fwi / pPx, fxWidth bits),
          U(attn.fhi - 1, fyWidth bits),
          U((attn.fwi / 2 + (attn.kw - 1) / 2) * attn.tCi / pPx, fxpMulCiWidth bits),
          Bool(attn.op == opType("Attn")),
          Bool(attn.mp == 1),
          Bool(attn.ri == 1),
          Bool(attn.ro == 1)
        ))
      case sps: SPSLayer =>
        sps.conv.map(conv =>
          CtrlFMapParamPort(
            U(conv.tCo, coWidth bits),
            U(conv.tCi / pPx, ciWidth bits),
            U((conv.kw - 1) / 2, kxWidth bits),
            U((conv.kh - 1) / 2, kyWidth bits),
            U(conv.fwi / pPx, fxWidth bits),
            U(conv.fhi - 1, fyWidth bits),
            U((conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx, fxpMulCiWidth bits),
            Bool(!(conv.op == opType("Conv"))),
            Bool(conv.mp == 1),
            Bool(conv.ri == 1),
            Bool(conv.ro == 1)
          ))
      case ssa: SSALayer =>
        (ssa.attn, ssa.conv).zipped.flatMap { (attn, convSeq) =>
          Seq.fill(attn.tCo * 3)(
            CtrlFMapParamPort(
              U(1, coWidth bits),
              U(attn.tCi / pPx, ciWidth bits),
              U((attn.kw - 1) / 2, kxWidth bits),
              U((attn.kh - 1) / 2, kyWidth bits),
              U(attn.fwi / pPx, fxWidth bits),
              U(attn.fhi - 1, fyWidth bits),
              U((attn.fwi / 2 + (attn.kw - 1) / 2) * attn.tCi / pPx, fxpMulCiWidth bits),
              Bool(attn.op == opType("Attn")),
              Bool(attn.mp == 1),
              Bool(attn.ri == 1),
              Bool(attn.ro == 1)
            )) ++
            convSeq.map { conv =>
              CtrlFMapParamPort(
                U(conv.tCo, coWidth bits),
                U(conv.tCi / pPx, ciWidth bits),
                U((conv.kw - 1) / 2, kxWidth bits),
                U((conv.kh - 1) / 2, kyWidth bits),
                U(conv.fwi / pPx, fxWidth bits),
                U(conv.fhi - 1, fyWidth bits),
                U((conv.fwi / 2 + (conv.kw - 1) / 2) * conv.tCi / pPx, fxpMulCiWidth bits),
                Bool(!(conv.op == opType("Conv"))),
                Bool(conv.mp == 1),
                Bool(conv.ri == 1),
                Bool(conv.ro == 1)
              )
            }
        }
      case _ => throw new Exception("Unexpected layer type")
    }
    val ram = Vec(initContent.slice(initFnCntPre2, initFnCntPre2 + depth).
      map(RegInit(_)).padTo(depth, Reg(initContent.last)))

    val sel = RegInit(U(min(max(fn - initFnCntPre2, 0), depth) % depth, log2Up(depth) bits))
    when (readArbitration.fire) {
      sel := sel + 1
      ram(sel).co := readArbitration.co
      ram(sel).ci := readArbitration.ci
      ram(sel).kx := readArbitration.kx
      ram(sel).ky := readArbitration.ky
      ram(sel).fx := readArbitration.fx
      ram(sel).fy := readArbitration.fy
      ram(sel).fxpMulCi := readArbitration.fxpMulCi
      ram(sel).op := readArbitration.op
      ram(sel).mp := readArbitration.mp
      ram(sel).ri := readArbitration.ri
      ram(sel).ro := Mux(ssaConvBlockCntOvflIfEnaReadArb, False, readArbitration.ro)
    }
  }

  val neuronParamBuffer = new Area {
    import neuronParamFifo.io.pop

    // initBias/initThresh -> (tCo * tWr * pWr)
    // pop.payload -> (pTr), ram -> (depth * tWr, pWr)
    val depth = neuronParamBufferDepth
    val initContent = (initBias.grouped(pWr).toSeq, initThresh.grouped(pWr).toSeq).zipped.map(
      (bias, thresh) => Vec((bias, thresh).zipped.map((b, t) =>
        CtrlBufferNeuronPort(S(b, biasWidth bits), S(t, threshWidth bits)))))
    val ram = Mem(initContent.take(depth * tWr).padTo(depth * tWr, initContent.last))

    val rReady = Bool()
    val tiCnt = UpCounter(pTr / pWr, rReady & pop.valid)
    val rsCnt = UpCounter(tWr, rReady & pop.valid)
    val address = UpCounter(tWr * depth, rReady & pop.valid) init(min(initContent.length, depth * tWr) % (depth * tWr))

    ram.write(
      address = address,
      data = Vec(pop.payload.grouped(pWr).toSeq.map(Vec(_)))(tiCnt),
      enable = rReady & pop.valid,
    )

    val rsOvfl = rsCnt.willOverflow
    pop.ready := rReady & tiCnt.willOverflowIfEna
  }

  val padding = new Area {
    import io.ctrlIn.padding._
    import io.ctrlOut.padding._
    import fMapParamMemory.readArbitration
    import fMapParamBuffer.ram

    val depth = fMapParamBufferDepth
    val coCntPre2 = DynBndUpCounter(cloneOf(ram.head.co), shift) init(initCoCntPre2, tCo(initFnCntPre2) - 1)
    val fnCntPre2AndCo = UpCounter(depth, coCntPre2.willOverflow) init(1)

    val fnCntPre2 = RegNextWhen(fnCntPre2AndCo.value, fnCntPre2AndCo.willEnable, U(0))

    coCntPre2.willShift := coCntPre2.willOverflowIfEna
    coCntPre2.setBound(ram(fnCntPre2AndCo).co - 1)


    val nEmpty = Bool()
    val doPop = coCntPre2.willOverflow
    val ramDepth = log2Up(depth)
    val ptrDepth = log2Up(depth) + 1
    val stock = min(fn, depth) - 1 // 1 = initFnCntPre2AndCo - initFnCntPre2
    assert(stock >= 0)
    val emptyTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1 + stock) {
      incr := readArbitration.fire
      decr := doPop
      nEmpty := value.msb
    }

    paddingNEmpty := nEmpty
    // ciCntBnd = tCi / pPx - 1
    ciCntBnd := RegNextWhen(ram(fnCntPre2).ci - 1,
      coCntPre2.willEnable, U(tCi(initFnCntPre1) / pPx - 1)).resized
    // fxCntBnd = fwp - 1 = fwi + (kx - 1) - 1
    fxCntBnd := RegNextWhen((((ram(fnCntPre2).fx << log2Up(pPx / 2)) +^ ram(fnCntPre2).kx) << 1) - 1,
      coCntPre2.willEnable, U(fwi(initFnCntPre1) + kw(initFnCntPre1) - 2)).resized
    // fyCntBnd = fhp - 1 = fhi + (ky - 1) - 1
    fyCntBnd := RegNextWhen(ram(fnCntPre2).fy +^ (ram(fnCntPre2).ky << 1),
      coCntPre2.willEnable, U(fhi(initFnCntPre1) + kh(initFnCntPre1) - 2)).resized
    // pxCntBnd = pPx + (kx - 1) - 1
    pxCntBnd := RegNextWhen((pPx - 1) +^ (ram(fnCntPre2).kx << 1),
      coCntPre2.willEnable, U(pPx + kw(initFnCntPre1) - 1 - 1)).resized

    // leftBnd = (kx - 1) / 2
    val leftBndPre1 = RegNextWhen(ram(fnCntPre2).kx, coCntPre2.willEnable, U(kw(initFnCntPre1) / 2))
    leftBnd := RegNextWhen(leftBndPre1, coCntPre2.willEnable, U(kw.head / 2)).resized
    // rightBnd = (fwi - 1) + (kx - 1) / 2
    // fwiMinus1Pre1 = (fwi - 1)
    val fwiMinus1Pre1 = RegNextWhen((ram(fnCntPre2).fx << log2Up(pPx)) - 1, coCntPre2.willEnable, U(fwi(initFnCntPre1) - 1))
    rightBnd := RegNextWhen(fwiMinus1Pre1 +^ leftBndPre1, coCntPre2.willEnable, U(fwi.head - 1 + kw.head / 2)).resized
    // upBnd = (ky - 1) / 2
    val upBndPre1 = RegNextWhen(ram(fnCntPre2).ky, coCntPre2.willEnable, U(kh(initFnCntPre1) / 2))
    upBnd := RegNextWhen(upBndPre1, coCntPre2.willEnable, U(kh.head / 2)).resized
    // downBnd = (fhi - 1) + (ky - 1) / 2
    // fniMinus1Pre1 = (fhi - 1)
    val fhiMinus1Pre1 = RegNextWhen(ram(fnCntPre2).fy, coCntPre2.willEnable, U(fhi(initFnCntPre1) - 1))
    downBnd := RegNextWhen(fhiMinus1Pre1 +^ upBndPre1, coCntPre2.willEnable, U(fhi.head - 1 + kh.head / 2)).resized

    assert(tCi.forall(ci => ci / pPx - 1 <= ciCntBnd.maxValue))
    assert((fwi, kw).zipped.forall((fx, kx) => fx + kx - 2 <= fxCntBnd.maxValue))  //
    assert((fhi, kh).zipped.forall((fy, ky) => fy + ky - 2 <= fyCntBnd.maxValue))  //
    assert(kw.forall(kx => pPx + kx - 2 <= pxCntBnd.maxValue))
    assert(kw.forall(kx => (kx - 1) / 2 <= leftBnd.maxValue))
    assert((fwi, kw).zipped.forall((fx, kx) => fx - 1 + (kx - 1) / 2 <= rightBnd.maxValue))
    assert(kh.forall(ky => (ky - 1) / 2 <= upBnd.maxValue))
    assert((fhi, kh).zipped.forall((fy, ky) => fy - 1 + (ky - 1) / 2 <= downBnd.maxValue))
  }

  val im2col = new Area {
    import io.ctrlIn.im2col._
    import io.ctrlOut.im2col.{tCi => tCiOrin, pPx => _, _}
    import io.ctrlOut.padding.im2colNEmpty
    import fMapParamMemory.readArbitration
    import fMapParamBuffer.ram

    val depth = fMapParamBufferDepth
    val coCntPre2 = DynBndUpCounter(cloneOf(ram.head.co), shift) init(initCoCntPre2, tCo(initFnCntPre2) - 1)
    val fnCntPre2AndCo = UpCounter(depth, coCntPre2.willOverflow) init(1)

    val fnCntPre2 = RegNextWhen(fnCntPre2AndCo.value, fnCntPre2AndCo.willEnable, U(0))

    coCntPre2.willShift := coCntPre2.willOverflowIfEna
    coCntPre2.setBound(ram(fnCntPre2AndCo).co - 1)

    // Buffer Ctrl
    val nFull, nEmpty = Bool()
    val stock = min(fn, depth)
    val ramDepth = log2Up(depth)
    val ptrDepth = log2Up(depth) + 1
    val doPop = coCntPre2.willOverflow
    val doPush = readArbitration.fire
    readArbitration.ready := nFull
    val emptyTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1 - 1 + stock) {
      incr := doPop          // Im2Col Pop
      decr := padding.doPop  // Padding Pop
      nEmpty := value.msb
    }
    val fullTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ptrDepth) - 1 - stock) {
      incr := doPop          // Buffer Pop
      decr := doPush         // Buffer Push
      nFull := value.msb
    }

    im2colNEmpty := nEmpty
    lastCo := RegNextWhen(coCntPre2.willOverflowIfEna,
      coCntPre2.willEnable, Bool(initCoCntPre1 == tCo(initFnCntPre1) - 1))
    // ciCntBnd = tCi / pPx - 1
    ciCntBnd := RegNextWhen(ram(fnCntPre2).ci - 1, coCntPre2.willEnable, U((tCi(initFnCntPre1) / pPx) - 1)).resized
    // kxCntBnd = kx - 1
    kxCntBnd := RegNextWhen(ram(fnCntPre2).kx << 1, coCntPre2.willEnable, U(kw(initFnCntPre1) - 1)).resized
    // kyCntBnd = ky - 1
    kyCntBnd := RegNextWhen(ram(fnCntPre2).ky << 1, coCntPre2.willEnable, U(kh(initFnCntPre1) - 1)).resized
    // fxCntBnd = fwo / pPx - 1
    fxCntBnd := RegNextWhen(ram(fnCntPre2).fx - 1, coCntPre2.willEnable, U((fwi(initFnCntPre1) / pPx) - 1)).resized
    // fyCntBnd = fho - 1
    fyCntBnd := RegNextWhen(ram(fnCntPre2).fy, coCntPre2.willEnable, U(fhi(initFnCntPre1) - 1)).resized

    // opMode
    opMode := RegNextWhen(ram(fnCntPre2).op, coCntPre2.willEnable, Bool(op(initFnCntPre1) == opType("Attn")))
    mxpEna := RegNextWhen(ram(fnCntPre2).mp, coCntPre2.willEnable, Bool(mp(initFnCntPre1) == 1))
    resInEna := RegNextWhen(ram(fnCntPre2).ri, coCntPre2.willEnable, Bool(ri(initFnCntPre1) == 1))
    resOutEna := RegNextWhen(ram(fnCntPre2).ro, coCntPre2.willEnable, Bool(ro(initFnCntPre1) == 1))
    // offsetPtrStride = fwp * tCi / pPx = (fwi + kx - 1) * tCi / pPx
    // fxpMulCiPre1 = (fwi / 2 + (kx - 1) / 2) * tCi / pPx
    val fxpMulCiDiv2Pre1 = RegNextWhen(ram(fnCntPre2).fxpMulCi,
      coCntPre2.willEnable, U((fwi(initFnCntPre1) / 2 + (kw(initFnCntPre1) - 1) / 2) * (tCi(initFnCntPre1) / pPx)))
    offsetPopPtrStride := RegNextWhen(fxpMulCiDiv2Pre1 << 1,
      coCntPre2.willEnable, U((fwi.head + kw.head - 1) * (tCi.head / pPx))).resized
    // basePopPtrStrideFxOvfl = tCi + (kx - 1) * tCi / pPx = (pPx + (kx - 1)) * tCi / pPx
    // ciPre1 = tCi, kwMinus1Div2MulCiDivPpxPre1 = (kx - 1) / 2 * tCi / pPx
    val ciPre1 = RegNextWhen(ram(fnCntPre2).ci << log2Up(pPx), coCntPre2.willEnable, U(tCi(initFnCntPre1)))
    val kwMinus1Div2MulCiDivPpxPre1 = RegNextWhen(ram(fnCntPre2).kx * ram(fnCntPre2).ci,
      coCntPre2.willEnable, U((kw(initFnCntPre1) - 1) / 2 * (tCi(initFnCntPre1) / pPx)))
    basePopPtrStrideFxOvfl := RegNextWhen(ciPre1 +^ (kwMinus1Div2MulCiDivPpxPre1 << 1),
      coCntPre2.willEnable, U(tCi.head + (kw.head - 1) * (tCi.head / pPx))).resized
    // basePopPtrStrideFyOvfl = tCi + ((kx - 1) + (ky - 1) * fwp) * tCi / pPx
    //                        = tCi + (kx - 1) * tCi / pPx + (ky - 1) * (fwi + (kx - 1)) * tCi / pPx
    // kyMinus1MulFwpMulCiDivPpxDiv4 = (ky - 1) / 2 * (fwi / 2 + (kx - 1) / 2) * tCi / pPx
    val kyMinus1MulFwpMulCiDivPpxDiv4 = RegNextWhen(ram(fnCntPre2).ky * ram(fnCntPre2).fxpMulCi,
      coCntPre2.willEnable, U((kh(initFnCntPre1) - 1) / 2 *
        (fwi(initFnCntPre1) / 2 + (kw(initFnCntPre1) - 1) / 2) * (tCi(initFnCntPre1) / pPx)))
    basePopPtrStrideFyOvfl := RegNextWhen(ciPre1 +^ (kwMinus1Div2MulCiDivPpxPre1 << 1) +^
      (kyMinus1MulFwpMulCiDivPpxDiv4 << 2), coCntPre2.willEnable,
      U(tCi.head + ((kw.head - 1) + (kh.head - 1) * (fwi.head + kw.head - 1)) * (tCi.head / pPx))).resized
    // tCi = tCi
    tCiOrin := RegNextWhen(ciPre1, coCntPre2.willEnable, U(tCi.head)).resized
    // tCiDiff = (tCiNext - tCi) / pPx * (0 until pPx)
    val ciDivPpxPre1 = RegNextWhen(ram(fnCntPre2).ci, coCntPre2.willEnable, U(tCi(initFnCntPre1) / pPx))
    tCiDiff := Vec((0 until pPx).map(p =>
      RegNextWhen(p * (ram(fnCntPre2).ci.intoSInt - ciDivPpxPre1.intoSInt),
        coCntPre2.willEnable, S(p * ((tCi(initFnCntPre1) - tCi.head) / pPx))))).resized
    // emptyTrackerDecrStride = 1 + (fwo / pPx) * (ky - 1)
    emptyTrackerDecrStride := RegNextWhen(((ram(fnCntPre2).fx * ram(fnCntPre2).ky) ## True).asUInt,
      coCntPre2.willEnable, U(1 + (fwi(initFnCntPre1) / pPx) * (kh(initFnCntPre1) - 1))).resized

    assert(tCi.forall(ci => ci / pPx - 1 <= ciCntBnd.maxValue))
    assert(kw.forall(kx => kx - 1 <= kxCntBnd.maxValue))
    assert(kh.forall(ky => ky - 1 <= kyCntBnd.maxValue))
    assert(fwi.forall(fx => fx / pPx - 1 <= fxCntBnd.maxValue)) //
    assert(fhi.forall(fy => fy - 1 <= fyCntBnd.maxValue))       //

    assert((fwi, tCi, kw).zipped.forall((fx, ci, kx) => (fx + kx - 1) * ci / pPx <= offsetPopPtrStride.maxValue)) //
    assert((tCi, kw).zipped.forall((ci, kx) => (pPx + kx - 1) * ci / pPx <= basePopPtrStrideFxOvfl.maxValue))
    assert((0 until pPx).forall(p => (tCi(p) + ((kw(p) - 1) + (kh(p) - 1) * fwi(p)) * tCi(p) / pPx) <= basePopPtrStrideFyOvfl.maxValue)) //
    assert(tCi.forall(ci => ci <= tCiOrin.maxValue))
    assert((1 until pPx).forall(p => (0 until pPx).forall(pp => pp * (tCi(p) - tCi(p - 1)) / pPx <= tCiDiff(pp).maxValue)))
    assert((fwi, kh).zipped.forall((fx, ky) => 1 + (fx / pPx) * (ky - 1) <= emptyTrackerDecrStride.maxValue)) //
  }

  val neuron = new Area {
    import io.ctrlIn.neuronEmptyTrackerDecr
    import io.ctrlIn.neuron._
    import io.ctrlOut.neuron._
    import io.ctrlOut.neuronNEmpty
    import neuronParamBuffer.{ram, rsOvfl, rReady}

    val depth = neuronParamBufferDepth
    val rsCnt = UpCounter(tWr, shiftRs)
    val readAddr, baseAddr = RegInit(U(0, log2Up(depth * tWr) bits))
    when (rsCnt.willEnable) {
      readAddr := readAddr + 1
      when (rsCnt.willOverflowIfEna) {
        when (shiftCo) {
          baseAddr := readAddr + 1
        } otherwise {
          readAddr := baseAddr
        }
      }
    }

    val nFull, nEmpty = Bool()
    val emptyStock = min(tCo.sum, depth)
    val fullStock = min(tCo.sum, depth)
    val ramDepth = log2Up(depth)
    val ptrDepth = log2Up(depth) + 1
    val doPop = shiftCo
    val doPush = rsOvfl
    rReady := nFull
    neuronNEmpty := nEmpty
    val emptyTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1 + emptyStock) {
      incr := doPush                   // Buffer Push
      decr := neuronEmptyTrackerDecr   // Buffer Pop
      nEmpty := value.msb
    }
    val fullTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ptrDepth) - 1 - fullStock) {
      incr := doPop                    // Buffer Pop
      decr := doPush                   // Buffer Push
      nFull := value.msb
    }

    val retData = ram.readSync(
      address = readAddr,
      enable = True
    )

    bias := Vec(retData.map(_.bias))
    thresh := RegNext(Vec(retData.map(_.thresh)))
  }

}