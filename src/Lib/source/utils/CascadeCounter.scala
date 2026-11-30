case class CascadeCounter(threshold: Seq[_],
                          init: Seq[Int] = Nil) {

  assert(threshold.forall(_.isInstanceOf[Seq[Int]]) || threshold.forall(_.isInstanceOf[Int]),
    "All cases must be of type Seq[Int] or Seq[Seq[Int]].")

  var thresholdIndex = 0
  val thresholdList: Seq[Seq[Int]] = threshold.flatMap {
    case seq: Seq[Int] => Some(seq)
    case int: Int      => Some(Seq(int))
    case _             => None
  }

  assert(thresholdList.map(_.length).distinct.length == 1,
    "All cases must have the same number of dimensions and cannot be empty.")

  val numCounter = thresholdList.map(_.length).head
  val value = if (init.nonEmpty) init.toArray else Array.fill(numCounter)(0)
  val carry = Array.fill(numCounter + 2)(0)

  def increment(cond: Boolean = true): Seq[Int] = {
    carry(0) = if (cond) 1 else 0
    (0 until numCounter).collectFirst {
      case n if {
        value(n) += carry(n)
        val exceed = value(n) >= thresholdList(thresholdIndex)(n)
        if (exceed) {
          value(n) = 0
          carry(n + 1) = 1
          if (n == numCounter - 1) {
            thresholdIndex = (thresholdIndex + 1) % thresholdList.length
            carry(n + 2) = if (thresholdIndex == 0) 1 else 0
          }
        } else {
          (n + 1 until numCounter + 2).foreach(i => carry(i) = 0)
        }
        !exceed || n == numCounter - 1
      } => value
    }.get
  }

  def getValue: Seq[Int] = value.toSeq :+ thresholdIndex
  def getCarry: Seq[Int] = carry.toSeq
  def getOvfl: Boolean = carry.last == 1
}
