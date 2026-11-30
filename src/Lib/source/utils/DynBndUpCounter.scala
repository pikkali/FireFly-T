import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

/**
 * Note that when the counter value is assigned by an external signal,
 * the willOverflowIfInc signal may be wrong.
 */
object DynBndUpCounter {
  def apply(start: BigInt, end: BigInt): DynBndUpCounter = new DynBndUpCounter(start = start, end = end)
  def apply(start: BigInt, end: BigInt, bnd: UInt): DynBndUpCounter = {
    val dynBndUpCounter = DynBndUpCounter(start = start, end = end)
    dynBndUpCounter.setBound(bnd)
    dynBndUpCounter
  }
  def apply(range: Range): DynBndUpCounter = {
    require(range.step == 1)
    DynBndUpCounter(start = range.low, end = range.high)
  }
  def apply(range: Range, bnd: UInt): DynBndUpCounter = {
    require(range.step == 1)
    val dynBndUpCounter = DynBndUpCounter(start = range.low, end = range.high)
    dynBndUpCounter.setBound(bnd)
    dynBndUpCounter
  }
  def apply(stateCount: BigInt): DynBndUpCounter = new DynBndUpCounter(start = 0, end = stateCount - 1)
  def apply(stateCount: BigInt, bnd: UInt): DynBndUpCounter = {
    val dynBndUpCounter = DynBndUpCounter(start = 0, end = stateCount - 1)
    dynBndUpCounter.setBound(bnd)
    dynBndUpCounter
  }
  def apply(bnd: UInt): DynBndUpCounter = DynBndUpCounter(start = 0, end = (BigInt(1) << widthOf(bnd)) - 1, bnd = bnd)
  def apply(bitCount: BitCount): DynBndUpCounter = new DynBndUpCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1)
  def apply(bitCount: BitCount, bnd: UInt): DynBndUpCounter = {
    val dynBndUpCounter = DynBndUpCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1)
    dynBndUpCounter.setBound(bnd)
    dynBndUpCounter
  }

  def apply(start: BigInt, end: BigInt, ena: Bool): DynBndUpCounter = {
    val dynBndUpCounter = DynBndUpCounter(start,end)
    when (ena) {
      dynBndUpCounter.enable() }
    dynBndUpCounter
  }
  def apply(start: BigInt, end: BigInt, ena: Bool, bnd: UInt): DynBndUpCounter = {
    val dynBndUpCounter = DynBndUpCounter(start, end)
    dynBndUpCounter.setBound(bnd)
    when (ena) {
      dynBndUpCounter.enable() }
    dynBndUpCounter
  }
  def apply(range : Range, ena: Bool): DynBndUpCounter = {
    require(range.step == 1)
    DynBndUpCounter(start = range.low, end = range.high, ena = ena)
  }
  def apply(range : Range, ena: Bool, bnd: UInt): DynBndUpCounter = {
    require(range.step == 1)
    val dynBndUpCounter = DynBndUpCounter(start = range.low, end = range.high, ena = ena)
    dynBndUpCounter.setBound(bnd)
    dynBndUpCounter
  }
  def apply(stateCount: BigInt, ena: Bool): DynBndUpCounter = DynBndUpCounter(start = 0, end = stateCount - 1, ena = ena)
  def apply(stateCount: BigInt, ena: Bool, bnd: UInt): DynBndUpCounter = DynBndUpCounter(start = 0, end = stateCount - 1, ena = ena, bnd = bnd)
  def apply(bnd: UInt, ena: Bool): DynBndUpCounter = DynBndUpCounter(start = 0, end = (BigInt(1) << widthOf(bnd)) - 1, ena = ena, bnd = bnd)
  def apply(bitCount: BitCount, ena: Bool): DynBndUpCounter = DynBndUpCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1, ena = ena)
  def apply(bitCount: BitCount, ena: Bool, bnd: UInt): DynBndUpCounter = DynBndUpCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1, ena = ena, bnd = bnd)
}

// start and end inclusive, Dynamic Bound Up Counter
class DynBndUpCounter(val start: BigInt, val end: BigInt) extends ImplicitArea[UInt] {
  require(start <= end)
  val willShift = False.allowOverride
  val willEnable = False.allowOverride
  val willClearIfEna = False.allowOverride

  def shift(): Unit = willShift := True
  def enable(): Unit = willEnable := True
  def clearIfEna(): Unit = willClearIfEna := True
  def setBound(bound: UInt): Unit = {
    upperBoundNext.removeAssignments()
    upperBoundNext := bound
  }

  val upperBoundNext = U(end, log2Up(end + 1) bits)
  val upperBoundEqualStartNext = upperBoundNext === U(start)
  val upperBoundNotEqualStartNext = upperBoundNext =/= U(start)
  val upperBoundEqualStart = RegNextWhen(upperBoundEqualStartNext, willShift & willEnable, False)
  val upperBoundNotEqualStart = RegNextWhen(upperBoundNotEqualStartNext, willShift & willEnable, False)

  // Saturation
  val upperBoundMinus1Next = (upperBoundNext - (upperBoundNext =/= U(start)).asUInt).resize(log2Up(end) bits)
  val upperBoundMinus1 = RegNextWhen(upperBoundMinus1Next, willShift & willEnable, U(end - 1, log2Up(end) bits))

  val valueNext = UInt(log2Up(end + 1) bit)
  val value = RegNextWhen(valueNext, willEnable) init(start)
  val willOverflowIfEna = if (end == start) True else
    RegNextWhen(Mux(willShift, upperBoundEqualStartNext,
      (value === upperBoundMinus1 & !willClearIfEna) | upperBoundEqualStart), willEnable, False)
  val willNotOverflowIfEna = if (end == start) False else
    RegNextWhen(Mux(willShift, upperBoundNotEqualStartNext,
      (value =/= upperBoundMinus1 | willClearIfEna) & upperBoundNotEqualStart), willEnable, True)

  val willClear = willClearIfEna & willEnable
  val willOverflow = willOverflowIfEna && willEnable
  val willNotOverflow = willNotOverflowIfEna && willEnable
  val willReset = (willClearIfEna | willOverflowIfEna) & willEnable

  valueNext := Mux(willOverflowIfEna | willClearIfEna, U(start), value + willEnable.asUInt).resized

  willOverflowIfEna.allowPruning()
  willNotOverflowIfEna.allowPruning()
  willOverflow.allowPruning()
  willNotOverflow.allowPruning()

  upperBoundNext.allowPruning()
  upperBoundEqualStartNext.allowPruning()
  upperBoundNotEqualStartNext.allowPruning()
  upperBoundMinus1Next.allowPruning()
  upperBoundEqualStart.allowPruning()
  upperBoundNotEqualStart.allowPruning()

  override def implicitValue: UInt = this.value

  /**
   * Convert this stream to a flow. It will send each value only once. It is "start declusive, end exclusive".
   * This means that the current value will only be sent if the DynBndUpCounter increments.
   */
  def toFlow: Flow[UInt] = {
    val flow = Flow(value)
    flow.payload := value
    flow.valid := willEnable
    flow
  }

  def init(initValue : BigInt): this.type = {
    value.removeInitAssignments()
    value.init(initValue)
    if (willOverflowIfEna.isReg) {
      willOverflowIfEna.init(Bool(initValue == end))
      willNotOverflowIfEna.init(Bool(initValue != end))
    }
    this
  }

  def init(initValue: BigInt, initUpperBound: BigInt): this.type = {
    value.removeInitAssignments()
    value.init(initValue)
    if (willOverflowIfEna.isReg) {
      willOverflowIfEna.init(Bool(initValue == initUpperBound))
      willNotOverflowIfEna.init(Bool(initValue != initUpperBound))
    }
    upperBoundEqualStart.removeInitAssignments()
    upperBoundEqualStart.init(Bool(start == initUpperBound))
    upperBoundNotEqualStart.removeInitAssignments()
    upperBoundNotEqualStart.init(Bool(start != initUpperBound))
    upperBoundMinus1.removeInitAssignments()
    upperBoundMinus1.init(if (initUpperBound > start) initUpperBound - 1 else initUpperBound)
    this
  }


  def initUpperBound(initUpperBound: BigInt): this.type = {
    if (willOverflowIfEna.isReg) {
      willOverflowIfEna.init(Bool(start == initUpperBound))
      willNotOverflowIfEna.init(Bool(start != initUpperBound))
    }
    upperBoundEqualStart.removeInitAssignments()
    upperBoundEqualStart.init(Bool(start == initUpperBound))
    upperBoundNotEqualStart.removeInitAssignments()
    upperBoundNotEqualStart.init(Bool(start != initUpperBound))
    upperBoundMinus1.removeInitAssignments()
    upperBoundMinus1.init(if (initUpperBound > start) initUpperBound - 1 else start)
    this
  }
}