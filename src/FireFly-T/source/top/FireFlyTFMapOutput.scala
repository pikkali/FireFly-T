import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.util.Random
import scala.language.postfixOps
import FireFlyTLayerDefs._


case class FireFlyTFMapOutput(axiDataWidth: Int, pCi: Int, pTs: Int,
                              pPx: Int, layer: Seq[LayerTrait]) extends Component {

  val isSCNN = (!layer.exists(_.isInstanceOf[SPSLayer]) && !layer.exists(_.isInstanceOf[SSALayer]))
  val isSpikingFormer = layer.length == 2 && layer.head.isInstanceOf[SPSLayer] && layer.last.isInstanceOf[SSALayer]
  assert((isSCNN || isSpikingFormer) && pPx * pTs * pCi == axiDataWidth)

  val io = new Bundle {
    val convInput = slave(Stream(Fragment(Vec(Vec(Bits(pCi bits), pTs), pPx))))
    val attnInput = slave(Stream(Fragment(Vec(Vec(Bits(pCi bits), pTs), pPx))))
    val fMapOutput = master(Axi4Stream(Axi4StreamConfig(
      dataWidth = axiDataWidth / 8, useKeep = true, useLast = true)))
  }

  noIoPrefix()


  if (isSCNN) {
    io.fMapOutput.valid := io.convInput.valid
    io.fMapOutput.data := io.convInput.fragment.asBits
    io.fMapOutput.last := io.convInput.last
    io.fMapOutput.keep.setAll()
    io.convInput.ready := io.fMapOutput.ready
    io.attnInput.ready := False
  } else {
    val spsLayer = layer.head.asInstanceOf[SPSLayer]
    val ssaLayer = layer.last.asInstanceOf[SSALayer]

    val cntEnable = RegInit(B(1, 3 bits))
    val spsConvCnt = UpCounter(spsLayer.conv.map(conv => conv.fho * conv.fwo / pPx *
      conv.tCo * conv.tWr * conv.pWr / pCi).sum, io.fMapOutput.fire & cntEnable(0))
    val ssaAttnCnt = UpCounter(ssaLayer.attn.head.fho * ssaLayer.attn.head.fwo / pPx *
      ssaLayer.attn.head.tCo * ssaLayer.attn.head.tWr * ssaLayer.attn.head.pWr / pCi, io.fMapOutput.fire & cntEnable(1))
    val ssaConvCnt = UpCounter(ssaLayer.conv.head.map(conv => conv.fho * conv.fwo / pPx *
      conv.tCo * conv.tWr * conv.pWr / pCi).sum, io.fMapOutput.fire & cntEnable(2))
    val ssaBlockCnt = UpCounter(ssaLayer.block.length, ssaConvCnt.willOverflow)

    when (io.fMapOutput.fire) {
      when ((cntEnable(0) & spsConvCnt.willOverflowIfEna) |
        (cntEnable(1) & ssaAttnCnt.willOverflowIfEna) |
        (cntEnable(2) & ssaConvCnt.willOverflowIfEna & ssaBlockCnt.willOverflowIfEna)) {
        cntEnable := cntEnable.rotateLeft(1)
      }
      when (cntEnable(2) & ssaConvCnt.willOverflowIfEna & !ssaBlockCnt.willOverflowIfEna) {
        cntEnable.drop(1) := cntEnable.drop(1).rotateLeft(1)
      }
    }

    io.fMapOutput.valid := Mux(cntEnable(1), io.attnInput.valid, io.convInput.valid)
    io.fMapOutput.data := Mux(cntEnable(1), io.attnInput.fragment, io.convInput.fragment).asBits
    io.fMapOutput.last := Mux(cntEnable(1), io.attnInput.last, io.convInput.last)
    io.fMapOutput.keep.setAll()
    io.convInput.ready := io.fMapOutput.ready & !cntEnable(1)
    io.attnInput.ready := io.fMapOutput.ready & cntEnable(1)
  }
}