import spinal.core._
import spinal.lib._

import scala.language.postfixOps

case class PriorityCarryLookAhead(groupSize: Int) extends Component {
  val io = new Bundle {
    val generateIn   = in Bits(groupSize bits)
    val carryIn      = in Bool()
    val generateOut  = out Bool()
    val carryOut     = out Bits(groupSize bits)
  }

  noIoPrefix()

  io.generateOut := io.generateIn.asBools.reduce(_ | _)

  io.carryOut.asBools.zipWithIndex.foreach { case (carry, i) =>
    carry := (io.generateIn ## io.carryIn).asBools.slice(0, i + 1).reduce(_ | _) }
}
