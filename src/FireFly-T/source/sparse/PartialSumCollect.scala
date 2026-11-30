import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps


case class PartialSumCollect(dataWidth: Int, readStep: Int, neuronThread: Int, neuronBlock: Int) extends Component {

  val io = new Bundle {
    val input = Vec(Vec(slave(Flow(Vec(Bits(dataWidth bits), neuronThread))), neuronBlock), readStep)
    val output = Vec(master(Flow(Vec(Bits(dataWidth bits), neuronThread))), neuronBlock)
  }

  noIoPrefix()

  val selCnt = Seq.fill(neuronBlock)(UpCounter(readStep))

  (0 until neuronBlock).foreach { nb =>
    selCnt(nb).willEnable := io.input.map(_(nb).valid).orR
    io.output(nb).valid := io.input.map(_(nb).valid).orR
    io.output(nb).payload := Vec(io.input.map(_(nb).payload))(selCnt(nb)) }

}

object PartialSumCollect {
  def main(args: Array[String]): Unit = {
    SpinalVerilog(PartialSumCollect(dataWidth = 12, readStep = 4, neuronThread = 16, neuronBlock = 8))
  }
}