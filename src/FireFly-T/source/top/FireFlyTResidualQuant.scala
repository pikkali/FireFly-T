import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.util.Random
import scala.language.postfixOps


case class FireFlyTResidualQuant(scale: Seq[Int]) extends Component {

  val io = new Bundle {
    val output = master(Stream(UInt(log2Up(scale.max + 1) bits)))
  }

  noIoPrefix()

  val mem = Mem(scale.map(U(_, log2Up(scale.max + 1) bits)))
  val readAddr = UpCounter(scale.length)
  val rCmd = Stream(cloneOf(readAddr.value))
  io.output << AnyMemReadSync(mem, rCmd).m2sPipe()

  // scale Read Command
  rCmd.valid := True
  rCmd.payload := readAddr
  when (rCmd.fire) {
    readAddr.enable()
  }
}