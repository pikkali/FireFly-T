import spinal.core._
import spinal.lib._
import scala.language.postfixOps

/**
 * Up/down counter with pre-computed +1/-1 paths for higher Fmax.
 */
class CounterUpDownFMax(states: BigInt, init: BigInt) extends Area {
  val incr, decr = Bool()
  val value = Reg(UInt(log2Up(states) bits)) init (init)
  val plusOne = KeepAttribute(value + 1)
  val minusOne = KeepAttribute(value - 1)
  val valueNext = Mux(incr, plusOne, minusOne)
  when(incr =/= decr) {
    value := valueNext
  }
}
