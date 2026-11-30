object DynamicIndexLocator {
  def apply(index: Int, cases: Seq[_]): Seq[Int] = {
    assert(cases.forall(_.isInstanceOf[Seq[Int]]) || cases.forall(_.isInstanceOf[Int]),
      "All cases must be of type Seq[Int] or Seq[Seq[Int]].")

    val nestedCases = cases.headOption match {
      case Some(_: Seq[Int]) => cases.collect { case s: Seq[Int] => s }
      case Some(_: Int)      => cases.collect { case i: Int => Seq(i) }.transpose
      case _                 => Seq.empty[Seq[Int]]
    }

    if (nestedCases.isEmpty || nestedCases.map(_.length).distinct.length != 1) {
      throw new IllegalArgumentException("All cases must have the same number of dimensions and cannot be empty.")
    }

    var start = 0
    nestedCases.zipWithIndex.collectFirst {
      case (dimensions, caseIndex) if {
        val totalElements = dimensions.product
        start = start + totalElements
        index >= start - totalElements && index <= start - 1
      } =>
        var offset = index - (start - dimensions.product)
        val indices = dimensions.map { dim =>
          val idx = offset % dim
          offset = offset / dim
          idx
        }
        indices :+ caseIndex
    }.getOrElse {
      throw new AssertionError(s"Index $index is out of range.")
    }
  }
}
