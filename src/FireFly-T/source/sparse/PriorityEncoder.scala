import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

case class PriorityEncoder(bitWidth: Int, priorityNum: Int, groupSize: Int) extends Component{

  val io = new Bundle {
    val inputs = in Bits(bitWidth bits)
    val outputs = out Vec(Bits(bitWidth bits), priorityNum)
    val clearMask = out Bits(bitWidth bits)
    val response = out Bits(bitWidth bits)
    val next = out Bits(bitWidth bits)
  }

  noIoPrefix()

  val carry = Vec.fill(priorityNum)(Vec(False +: Vec(Bool(), bitWidth - 1)))
  val numLevel = max(1, ceil(log(bitWidth) / log(groupSize)).toInt)

  val generate = (0 until numLevel).map { i =>
    Vec.fill(priorityNum)(Vec(Bool(), (bitWidth + pow(groupSize, i).toInt - 1) / pow(groupSize, i).toInt)) }

  val priorityCLA = (0 until numLevel).map( i =>
    Seq.fill(priorityNum)((0 until (bitWidth + pow(groupSize, i).toInt - 1) / pow(groupSize, i).toInt).
      grouped(groupSize).toSeq.map( g => PriorityCarryLookAhead(g.length) )) )

  generate(0).zipWithIndex.foreach { case (g, i) =>
    if (i == 0) g := io.inputs.asBools
    else g := Vec((io.inputs.asBools, carry(i - 1)).zipped.map(_ & _)) }

  for {
    p <- 0 until priorityNum
    l <- 0 until numLevel
  } {
    val gGroup = generate(l)(p).grouped(groupSize).toSeq.map(x => Vec(x).asBits)
    priorityCLA(l)(p).zipWithIndex.foreach { case (pCla, i) =>
      pCla.io.generateIn := gGroup(i)
      pCla.io.carryIn := carry(p)(i * pow(groupSize, l + 1).toInt)
      pCla.io.carryOut.asBools.zipWithIndex.tail.foreach { case (c, j) =>
        carry(p)(i * pow(groupSize, l + 1).toInt + j * pow(groupSize, l).toInt) := c }
      if (l != numLevel - 1) {
        generate(l + 1)(p)(i) := pCla.io.generateOut
      }
    }
  }

  (io.outputs, generate(0), carry).zipped.foreach(_ := _.asBits & ~_.asBits)
  io.response := io.inputs & ~carry.last.asBits
  io.clearMask := ~io.inputs | carry.last.asBits
  io.next := io.inputs & carry.last.asBits

}

object PriorityEncoder {
  def main(args: Array[String]): Unit = {
    SpinalVerilog(PriorityEncoder(bitWidth = 16, priorityNum = 4, groupSize = 4))
  }
}