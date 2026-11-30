import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps


object PrioritySel {
  def apply(input: Bits): Bits = {
    require(widthOf(input) > 0)

    val inputWidth = widthOf(input)
    if (inputWidth == 1) {
      input
    } else {
      val padInput = input.resize(1 << log2Up(inputWidth))
      val padInputWidth = widthOf(padInput)

      // split the input into two parts and recursively call PrioritySel
      val lowPart = PrioritySel(padInput(0 until padInputWidth / 2))
      val highPart = PrioritySel(padInput(padInputWidth / 2 until padInputWidth))

      // valid indicates that either low part or right part has at least one bit is set
      val valid = lowPart.msb | highPart.msb
      // address is the index of the first 1 in the input (lsb prior to msb)
      val address = Mux(lowPart.msb, False ## lowPart.dropHigh(1), highPart)

      valid ## address
    }
  }
}