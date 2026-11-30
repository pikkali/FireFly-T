import spinal.core._
import spinal.lib._

import scala.language.postfixOps
import scala.math._

object AndCount {
  def apply(input: Vec[Bits], lutSize: Int = 6) = {
    assert(input.map(widthOf(_)).distinct.length == 1)
    val bitWidth = widthOf(input.head)
    val vecSize = input.length
    val andCount = new AndCount(bitWidth, vecSize, lutSize)
    andCount.io.input := input
    andCount.io.output
  }
}

class AndCount(bitWidth: Int = 18, vecSize: Int = 2, lutSize: Int = 6) extends Component {

  require(vecSize <= lutSize && vecSize != 1, "vecSize > lutSize or vecSize == 1 is not efficient")
  require(bitWidth >= 1 && vecSize >= 1 && lutSize >= 1, "bitWidth, vecSize and lutSize should be greater than 0")
  require(bitWidth / max(1, lutSize / vecSize) / lutSize <= lutSize, "Currently only support " +
    "bitWidth / (lutSize / vecSize) / lutSize <= lutSize (while it still could be implemented " +
    "with the same method, but need to change the level of the tree)")

  val io = new Bundle {
    val input = in(Vec(Bits(bitWidth bits), vecSize))
    val output = out(UInt(log2Up(bitWidth + 1) bits))
  }

  noIoPrefix()


  // LUT6-optimized AND-PopCount reduction tree
  val latency = 3
  val groupSize = max(1, lutSize / vecSize)
  val andLutSize = max(lutSize, groupSize * vecSize)

  val andCntLut = (vecSize until andLutSize + 1).map(ls =>
    Vec((BigInt(0) until BigInt(1) << ls).map { x =>
      val splitX = x.toString(2).reverse.padTo(ls, '0').
        grouped(ls / vecSize).toList.map(BigInt(_, 2))
      U(splitX.reduce(_ & _).toString(2).count(_ == '1'), log2Up(ls / vecSize + 1) bits) }))

  val popCntLut = (1 until lutSize + 1).map(ls =>
    Vec((BigInt(0) until BigInt(1) << ls).map(x =>
      U(x.toString(2).count(_ == '1'), log2Up(ls + 1) bits))))

  val lv0 = RegNext(Vec(io.input.map(_.asBools).transpose.      // (bitWidth, vecSize)
    grouped(groupSize).toSeq.                                   // (bitWidth / groupSize, groupSize, vecSize)
    map(_.transpose.flatten.asBits.asUInt).                     // (bitWidth / groupSize, lutSize)
    map(x => andCntLut(widthOf(x) - vecSize)(x).asBools)))      // (bitWidth / groupSize, log2Up(groupSize + 1))

  val lv1 = (0 until lv0.map(_.length).max).map { col =>  // (bitWidth / groupSize, log2Up(groupSize + 1))
    lv0.collect { case row if col < row.length => row(col) } }. // (log2Up(groupSize + 1), bitWidth / groupSize)
    map(_.grouped(lutSize).toSeq.map(x =>                       // (log2Up(groupSize + 1), bitWidth / groupSize / lutSize, lutSize)
      RegNext(popCntLut(x.length - 1)(x.asBits.asUInt))))       // (log2Up(groupSize + 1), bitWidth / groupSize / lutSize, log2Up(lutSize + 1))

  val lv2 = lv1.zipWithIndex.map { case (x, i) =>               // (log2Up(groupSize + 1), log2Up(bitWidth / groupSIze + 1))
    x.reduceBalancedTree(_ +^ _) << i }

  io.output := RegNext(lv2.reduceBalancedTree(_ +^ _)).resized  // (log2Up(bitWidth + 1))
}
