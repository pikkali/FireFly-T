import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinal.lib.bus.amba4.axis._

import scala.language.postfixOps
import FireFlyTLayerDefs._

case class FireFlyTWidth(fraction: Int, pSum: Int, residual: Int, weight: Int, bias: Int,
                         thresh: Int, conv: Int, attn: Int, axiAddr: Int, axiData: Int)

case class FireFlyTDepth(param: Int, fMapParamBuf: Int, neuronParamBuf: Int,
                         im2col: Int, neuron: Int, weight: Int, weightFifo: Int,
                         pSum: Int, residual: Int, maxPool: Int, conv: Int,
                         attnQ: Int, attnK: Int, attnV: Int, attnQK: Int, attnQKV: Int)

case class FireFlyTInit(weight: Seq[Seq[Seq[Int]]], bias: Seq[Int], thresh: Seq[Int],
                        scale: Seq[Int], deltaQK: Seq[Int], deltaQKV: Seq[Int], tCoWeight: Int, tCoNeuron: Int)

case class FireFlyTConfig(mux: Int, worker: Int, pWw: Int, tWw: Int, pWr: Int,
                          tWr: Int, pRw: Int, tRw: Int, pRr: Int, tRr: Int,
                          pTr: Int, tTr: Int, pCi: Int, pTs: Int, pPx: Int)

/**
 * FireFly-T top-level dual-engine overlay architecture.
 *
 * Automatically instantiates the Binary Engine and attention/residual buffers when
 * the target network contains spiking attention or residual connections (e.g., Spikingformer),
 * and prunes them for pure spiking CNNs (e.g., CIFAR-Net).
 */
case class FireFlyT(width: FireFlyTWidth, depth: FireFlyTDepth,
                    init: FireFlyTInit, config: FireFlyTConfig,
                    layer: Seq[LayerTrait]) extends Component {

  import config._

  val Seq(op, mp, ri, ro, tCi, tCo, fwi, fhi, fwp, fhp, fwo, fho, kw, kh) = layer.collectFirst {
    case conv: ConvLayer =>
      Seq(conv.op, conv.mp, conv.ri, conv.ro, conv.tCi, conv.tCo, conv.fwi,
        conv.fhi, conv.fwp, conv.fhp, conv.fwo, conv.fho, conv.kw, conv.kh)
    case attn: AttnLayer =>
      Seq(attn.op, attn.mp, attn.ri, attn.ro, attn.tCi, attn.tCo, attn.fwi,
        attn.fhi, attn.fwp, attn.fhp, attn.fwo, attn.fho, attn.kw, attn.kh)
    case sps: SPSLayer =>
      Seq(sps.conv.head.op, sps.conv.head.mp, sps.conv.head.ri, sps.conv.head.ro,
        sps.conv.head.tCi, sps.conv.head.tCo, sps.conv.head.fwi, sps.conv.head.fhi,
        sps.conv.head.fwp, sps.conv.head.fhp, sps.conv.head.fwo, sps.conv.head.fho,
        sps.conv.head.kw, sps.conv.head.kh)
    case ssa: SSALayer =>
      Seq(ssa.attn.head.op, ssa.attn.head.mp, ssa.attn.head.ri, ssa.attn.head.ro,
        ssa.attn.head.tCi, ssa.attn.head.tCo, ssa.attn.head.fwi, ssa.attn.head.fhi,
        ssa.attn.head.fwp, ssa.attn.head.fhp, ssa.attn.head.fwo, ssa.attn.head.fho,
        ssa.attn.head.kw, ssa.attn.head.kh)
  }.getOrElse(throw new IllegalArgumentException("Layer sequence cannot be empty."))

  val attnSpecOpt: Option[(Int, Int, Int)] = layer.collectFirst {
    case attn: AttnLayer =>
      assert(attn.fwi == attn.fwp && attn.fwi == attn.fwo &&
        attn.fhi == attn.fhp && attn.fhi == attn.fho)
      (attn.fwi, attn.fhi, attn.tCo)
    case ssa: SSALayer =>
      val (fwi, fhi) = (ssa.attn.head.fwi, ssa.attn.head.fhi)
      assert(ssa.attn.forall(x => x.fwi == fwi && x.fwp == fwi && x.fwo == fwi &&
        x.fhi == fhi && x.fhp == fhi && x.fho == fhi))
      (ssa.attn.head.fwi, ssa.attn.head.fhi, ssa.attn.head.tCo)
  }
  val hasAttention: Boolean = attnSpecOpt.isDefined
  val (attnFw, attnFh, attnCo) = attnSpecOpt.getOrElse((8, 8, 1))

  val resSpecOpt: Option[(Int, Int)] = {
    val results = layer.collect {
      case conv: ConvLayer if conv.ro == 1 =>
        assert(conv.mp == 0)
        Seq((conv.fwo, conv.fho))
      case attn: AttnLayer if attn.ro == 1 =>
        throw new IllegalArgumentException("Residual layer cannot be attention layer.")
      case sps: SPSLayer =>
        sps.conv.collect { case conv if conv.ro == 1 => (conv.fwo, conv.fho) }
      case ssa: SSALayer =>
        ssa.attn.collect { case attn if attn.ro == 1 =>
          throw new IllegalArgumentException("Residual layer cannot be attention layer.") } ++
          ssa.conv.flatten.collect { case conv if conv.ro == 1 => (conv.fwo, conv.fho) }
    }.flatten

    results match {
      case Nil => None
      case head :: tail =>
        require(tail.forall(res => res._1 == head._1 && res._2 == head._2),
          "Residual layers must have the same fwo and fho values.")
        Some(head)
    }
  }
  val hasResidual: Boolean = resSpecOpt.isDefined
  val (resFw, resFh) = resSpecOpt.getOrElse((pPx, 1))

  assert(worker * mux <= pCi)
  assert(init.weight.map(_.length).distinct.length == 1)
  if (hasAttention) {
    assert(init.deltaQK.length == init.deltaQKV.length && isPow2(init.deltaQK.length))
  }
  assert(pWr * tWr == pWw * tWw && pWr * tWr == pRw * tRw &&
    pWr * tWr == pTr * tTr && pRr == pWr && pRr == pRw && tRr == tRw)
  require(width.weight <= 12 && width.pSum <= 12)
  require(width.conv % pPx * pTs * pWr == 0)
  require(depth.conv >= pPx * pTs * pWr * tWr / width.conv)

  val axisCfg = Axi4StreamConfig(
    dataWidth = width.axiData / 8, useKeep = true, useLast = true)

  val io = new Bundle {
    val fMapInput  = slave(Axi4Stream(axisCfg))
    val resInput   = slave(Axi4Stream(axisCfg))
    val resOutput  = master(Axi4Stream(axisCfg))
    val fMapOutput = master(Axi4Stream(axisCfg))
    val paramInput = slave(Axi4Stream(axisCfg))
  }

  noIoPrefix()

  Axi4SpecRenamer(io.fMapInput)
  Axi4SpecRenamer(io.resInput)
  Axi4SpecRenamer(io.resOutput)
  Axi4SpecRenamer(io.fMapOutput)
  Axi4SpecRenamer(io.paramInput)

  val module = new Area {
    // Param Input
    val mergeParam = FireFlyTParamInput(width.axiData, width.bias, width.thresh,
      width.weight, pWw, pTr, pCi, init.tCoWeight, init.tCoNeuron)

    // Global Orchestrator
    val ctrlBuffer = CtrlBuffer(width.bias, width.thresh, depth.fMapParamBuf,
      depth.neuronParamBuf, depth.neuron, init.bias, init.thresh, pPx, pWr, tWr, pTr, tTr, layer)
    val padding = Im2colPadding(width.axiData, pCi, pTs, pPx, tCi, tCo, fwp, fhp, kw, kh)
    val im2col = Im2col(pCi, pTs, pPx, tCo, tCi, fwp, fhp, kw, kh, op, mp, ri, ro, depth.im2col)

    // Sparse Engine
    val weightMux = WeightMux(init.weight, width.weight, pCi, depth.weight,
      depth.weightFifo, depth.residual, mux, worker, pPx * pTs, pWw, tWw, pWr, tWr)
    val denseInt12XAddPE = DenseInt12XAddPE(mux * worker, pPx * pTs, pWr, tWr)
    val partialSumCollect = PartialSumCollect(12, tWr, pWr, pPx * pTs)
    val denseNeuronPE = DenseNeuronPE(width.fraction, log2Up(init.scale.max + 1),
      12, width.residual, width.bias, width.thresh, depth.pSum, pWr, pTs, pPx)
    val denseNeuronPEMaxPool = DenseNeuronPEMaxPool(pWr, tWr, pTs, pPx, depth.maxPool)

    // Feature & Residual Buffers
    val convBuffer = SparseEngineConvBuffer(depth = depth.conv)
    val scaleStream = FireFlyTResidualQuant(init.scale)

    val resInBuffer = hasResidual generate SparseEngineResInBuffer(
      axiDataWidth = width.axiData, residualWidth = width.residual,
      pPx = pPx, pTs = pTs, pWr = pWr, tWr = tWr, depth = depth.residual)
    val resOutBuffer = hasResidual generate SparseEngineResOutBuffer(
      axiDataWidth = width.axiData, residualWidth = width.residual,
      resFw = resFw, resFh = resFh, pPx = pPx, pTs = pTs, pWr = pWr, tWr = tWr, depth = depth.residual)

    // Attention Buffers & Binary Engine (instantiated only for transformer workloads)
    val attnQBuffer   = hasAttention generate SparseEngineAttnQBuffer(fw = attnFw, fh = attnFh, depth = depth.attnQ)
    val attnKBuffer   = hasAttention generate SparseEngineAttnKBuffer(fw = attnFw, fh = attnFh, depth = depth.attnK)
    val attnVBuffer   = hasAttention generate SparseEngineAttnVBuffer(fw = attnFw, fh = attnFh, depth = depth.attnV)
    val attnQKBuffer  = hasAttention generate SparseEngineAttnQKBuffer(fw = attnFw, fh = attnFh, depth = depth.attnQK)
    val attnQKVBuffer = hasAttention generate SparseEngineAttnQKVBuffer(fw = attnFw, fh = attnFh, depth = depth.attnQKV)
    val binaryEngine  = hasAttention generate BinaryEngine(1, 4, 2, 4, 2, 32)
    val deltaStream   = hasAttention generate FireFlyTDelta(attnFh, attnFw, pTs, attnCo, tWr * pWr, init.deltaQK, init.deltaQKV)
    val mergeOutput   = hasAttention generate FireFlyTFMapOutput(width.axiData, pCi, pTs, pPx, layer)
  }

  val connect = new Area {
    import module._

    // Param Input
    io.paramInput >> mergeParam.io.paramInput
    mergeParam.io.weightOutput >> weightMux.io.wCmd
    mergeParam.io.neuronOutput >> ctrlBuffer.io.neuronInput

    // Global Ctrl
    ctrlBuffer.io.ctrlIn := CtrlBufferInPort(padding.io.ctrlOut, im2col.io.ctrlOut,
      denseNeuronPE.io.ctrlOut, weightMux.io.ctrlOut.neuronEmptyTrackerDecr)

    // Padding + Im2col
    io.fMapInput >> padding.io.input
    padding.io.output >> im2col.io.push
    padding.io.ctrlIn := ctrlBuffer.io.ctrlOut.padding
    im2col.io.ctrlIn := Im2colCtrlInPort(padding.io.ctrlOut, ctrlBuffer.io.ctrlOut.im2col)

    // SparseEncoder + WeightMux
    weightMux.io.input.arbitrationFrom(im2col.io.pop)
    weightMux.io.input.payload.zipWithIndex.foreach(x =>
      x._1 := im2col.io.pop.payload(x._2 / pTs)(x._2 % pTs))

    val resInCtrlOut = if (hasResidual) resInBuffer.io.ctrlOut else {
      val port = SparseEngineResInBufferCtrlOutPort()
      port.emptyTrackerIncr := False
      port
    }
    val resOutCtrlOut = if (hasResidual) resOutBuffer.io.ctrlOut else {
      val port = SparseEngineResOutBufferCtrlOutPort()
      port.nFull := True
      port
    }
    val attnQCtrlOut = if (hasAttention) attnQBuffer.io.ctrlOut else {
      val port = SparseEngineAttnQBufferCtrlOutPort()
      port.nFull := True
      port.lastReduce := False
      port.lastFMap := False
      port.fullTrackerDecr := False
      port
    }
    val attnKCtrlOut = if (hasAttention) attnKBuffer.io.ctrlOut else {
      val port = SparseEngineAttnKBufferCtrlOutPort()
      port.nFull := True
      port
    }
    val attnVCtrlOut = if (hasAttention) attnVBuffer.io.ctrlOut else {
      val port = SparseEngineAttnVBufferCtrlOutPort()
      port.nFull := True
      port
    }

    weightMux.io.ctrlIn := WeightMuxCtrlInPort(
      im2col.io.ctrlOut, convBuffer.io.ctrlOut, attnQCtrlOut,
      attnKCtrlOut, attnVCtrlOut, resInCtrlOut,
      resOutCtrlOut, ctrlBuffer.io.ctrlOut.neuronNEmpty)

    // AdderPE
    denseInt12XAddPE.io.ctrlIn := DenseInt12XAddPECtrlInPort(weightMux.io.ctrlOut)
    for {
      rs <- 0 until tWr
      wb <- 0 until pPx * pTs
    } {
      denseInt12XAddPE.io.input(rs)(wb).valid := weightMux.io.output(rs)(wb).valid
      denseInt12XAddPE.io.input(rs)(wb).last := weightMux.io.output(rs)(wb).last
      for {
        wt <- 0 until worker
        mw <- 0 until mux
      } {
        denseInt12XAddPE.io.input(rs)(wb).fragment(wt * mux + mw).data :=
          Vec(weightMux.io.output(rs)(wb).fragment(wt)(mw).data.
            map(_.asSInt.resize(12 bits).asBits))
        denseInt12XAddPE.io.input(rs)(wb).fragment(wt * mux + mw).vld :=
          weightMux.io.output(rs)(wb).fragment(wt)(mw).vld
      }
    }

    // Residual Path
    if (hasResidual) {
      io.resInput >> resInBuffer.io.push
      resInBuffer.io.pop >> denseNeuronPE.io.resInput
      denseNeuronPE.io.resOutput >> resOutBuffer.io.push
      resOutBuffer.io.pop >> io.resOutput
      resOutBuffer.io.ctrlIn.fullTrackerDecr := weightMux.io.ctrlOut.resOutFullTrackerDecr
    } else {
      denseNeuronPE.io.resInput.valid := False
      denseNeuronPE.io.resInput.payload := cloneOf(denseNeuronPE.io.resInput.payload).getZero
      io.resInput.ready := denseNeuronPE.io.resInput.ready
      io.resOutput.valid := False
      io.resOutput.payload := cloneOf(io.resOutput.payload).getZero
    }

    // NeuronPE
    denseInt12XAddPE.io.output.zip(partialSumCollect.io.input).
      foreach(_.zipped.foreach(_ >> _))
    denseNeuronPE.io.ctrlIn := DenseNeuronPECtrlInPort(
      scaleStream.io.output.payload, denseInt12XAddPE.io.ctrlOut, ctrlBuffer.io.ctrlOut)
    for {
      px <- 0 until pPx
      ts <- 0 until pTs
    } {
      denseNeuronPE.io.input(px)(ts).valid :=
        partialSumCollect.io.output(px * pTs + ts).valid
      denseNeuronPE.io.input(px)(ts).payload :=
        Vec(partialSumCollect.io.output(px * pTs + ts).payload.map(_.asSInt))
    }

    // MaxPool
    denseNeuronPE.io.output >> denseNeuronPEMaxPool.io.push
    denseNeuronPEMaxPool.io.ctrlIn :=
      DenseNeuronPEMaxPoolCtrlInPort(denseNeuronPE.io.ctrlOut)
    scaleStream.io.output.ready := denseNeuronPE.io.ctrlOut.shiftScale

    // SparseEngineConvBuffer
    convBuffer.io.push.valid := denseNeuronPEMaxPool.io.pop.valid &
      denseNeuronPEMaxPool.io.ctrlOut.opMask(0)
    convBuffer.io.push.payload := denseNeuronPEMaxPool.io.pop.payload
    convBuffer.io.ctrlIn.fullTrackerDecr := weightMux.io.ctrlOut.convFullTrackerDecr

    if (hasAttention) {
      convBuffer.io.pop >> mergeOutput.io.convInput

      // Attention Q/K/V Buffers
      attnKBuffer.io.push.valid := denseNeuronPEMaxPool.io.pop.valid &
        denseNeuronPEMaxPool.io.ctrlOut.opMask(1)
      attnKBuffer.io.push.payload := denseNeuronPEMaxPool.io.pop.payload
      attnKBuffer.io.ctrlIn.fullTrackerDecr := weightMux.io.ctrlOut.attnKFullTrackerDecr

      attnQBuffer.io.push.valid := denseNeuronPEMaxPool.io.pop.valid &
        denseNeuronPEMaxPool.io.ctrlOut.opMask(2)
      attnQBuffer.io.push.payload := denseNeuronPEMaxPool.io.pop.payload
      attnQBuffer.io.ctrlIn.fullTrackerDecr := weightMux.io.ctrlOut.attnQFullTrackerDecr

      attnVBuffer.io.push.valid := denseNeuronPEMaxPool.io.pop.valid &
        denseNeuronPEMaxPool.io.ctrlOut.opMask(3)
      attnVBuffer.io.push.payload := denseNeuronPEMaxPool.io.pop.payload
      attnVBuffer.io.ctrlIn.fullTrackerDecr := weightMux.io.ctrlOut.attnVFullTrackerDecr

      // Binary Engine
      val binaryEngineOp = RegInit(False)
      binaryEngineOp.setWhen(attnQBuffer.io.pop.fire & attnQBuffer.io.ctrlOut.lastFMap)
      binaryEngineOp.clearWhen(attnQKBuffer.io.pop.fire & attnQKBuffer.io.ctrlOut.lastFMap)

      binaryEngine.io.ctrlIn.startVld := Mux(binaryEngineOp,
        attnQKBuffer.io.pop.valid & attnVBuffer.io.pop.valid & attnQKVBuffer.io.ctrlOut.nFull,
        attnQBuffer.io.pop.valid & attnKBuffer.io.pop.valid & attnQKBuffer.io.ctrlOut.nFull)
      binaryEngine.io.ctrlIn.endOfVld := Mux(binaryEngineOp,
        attnQKBuffer.io.ctrlOut.lastReduce, attnQBuffer.io.ctrlOut.lastReduce)
      binaryEngine.io.ctrlIn.nFirst := RegNextWhen(
        Mux(binaryEngineOp, !attnQKBuffer.io.ctrlOut.lastReduce, !attnQBuffer.io.ctrlOut.lastReduce),
        Mux(binaryEngineOp, attnQKBuffer.io.pop.fire, attnQBuffer.io.pop.fire), False)
      binaryEngine.io.ctrlIn.engineOp := binaryEngineOp

      // Buffer Ready
      attnQBuffer.io.pop.ready := !binaryEngineOp &
        attnKBuffer.io.pop.valid & attnQKBuffer.io.ctrlOut.nFull
      attnKBuffer.io.pop.ready := !binaryEngineOp &
        attnQBuffer.io.pop.valid & attnQKBuffer.io.ctrlOut.nFull
      attnQKBuffer.io.pop.ready := binaryEngineOp &
        attnVBuffer.io.pop.valid & attnQKVBuffer.io.ctrlOut.nFull
      attnVBuffer.io.pop.ready := binaryEngineOp &
        attnQKBuffer.io.pop.valid & attnQKVBuffer.io.ctrlOut.nFull

      // Buffer Valid
      (attnQKBuffer.io.push, binaryEngine.io.output,
        binaryEngine.io.ctrlOut.engineOp).zipped.foreach(_.valid := _.valid & !_)
      (attnQKVBuffer.io.push, binaryEngine.io.output,
        binaryEngine.io.ctrlOut.engineOp).zipped.foreach(_.valid := _.valid & _)
      attnQKBuffer.io.ctrlIn.fullTrackerDecr := attnQBuffer.io.ctrlOut.fullTrackerDecr
      attnQKVBuffer.io.ctrlIn.fullTrackerDecr := attnQKBuffer.io.ctrlOut.fullTrackerDecr

      deltaStream.io.output.ready := binaryEngine.io.output.head.valid
      for (gn <- 0 until binaryEngine.gridNDim) {
        val delta = Delay(deltaStream.io.output.payload, gn)
        for {
          tm <- 0 until binaryEngine.tileMDim
          tn <- 0 until binaryEngine.tileNDim
        } {
          attnQKBuffer.io.push(gn).payload(tm)(tn) :=
            binaryEngine.io.output(gn).payload(tm)(tn)(0).asUInt >= delta
          attnQKVBuffer.io.push(gn).payload(tm)(tn) :=
            binaryEngine.io.output(gn).payload(tm)(tn)(0).asUInt >= delta
        }
        binaryEngine.io.MDimData(gn) := Delay(Mux(binaryEngineOp,
          Vec(attnQKBuffer.io.pop.payload.map(x =>
            Vec(x.asBits)).grouped(binaryEngine.tileNDim).toSeq(gn)),
          Vec(attnQBuffer.io.pop.payload.map(x =>
            Vec(x.asBits)).grouped(binaryEngine.tileNDim).toSeq(gn))), gn)
        binaryEngine.io.NDimData(gn) := Delay(Mux(binaryEngineOp,
          Vec(attnVBuffer.io.pop.payload.map(x =>
            Vec(x.asBits)).grouped(binaryEngine.tileNDim).toSeq(gn)),
          Vec(attnKBuffer.io.pop.payload.map(x =>
            Vec(x.asBits)).grouped(binaryEngine.tileNDim).toSeq(gn))), gn)
      }
      attnQKVBuffer.io.pop >> mergeOutput.io.attnInput
      mergeOutput.io.fMapOutput >> io.fMapOutput
    } else {
      io.fMapOutput.valid := convBuffer.io.pop.valid
      io.fMapOutput.data := convBuffer.io.pop.fragment.asBits
      io.fMapOutput.last := convBuffer.io.pop.last
      io.fMapOutput.keep.setAll()
      convBuffer.io.pop.ready := io.fMapOutput.ready
    }
  }
}
