import scala.util.Random
import scala.math._
import java.nio.file._
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io._


object Utils {

  object TruncationType extends Enumeration {
    type TruncationType = Value
    val TwosComplement, Clamping = Value
  }

  import TruncationType._

  def truncSBigInt(data: BigInt, width: Int, truncType: TruncationType = TwosComplement): BigInt = {
    require(width > 0, "Width must be a positive integer")

    val maxUnsigned = (BigInt(1) << width) - 1
    val minSigned = - (BigInt(1) << (width - 1))
    val maxSigned = (BigInt(1) << (width - 1)) - 1

    truncType match {
      case TwosComplement =>
        ((data - minSigned) & maxUnsigned) + minSigned
      case Clamping =>
        if (data < minSigned) minSigned
        else if (data > maxSigned) maxSigned
        else data
      case _ => throw new IllegalArgumentException("Unsupported truncation type")
    }
  }

  def truncUBigInt(data: BigInt, width: Int, truncType: TruncationType = TwosComplement): BigInt = {
    require(width > 0, "Width must be a positive integer")

    val minUnsigned = BigInt(0)
    val maxUnsigned = (BigInt(1) << width) - 1

    truncType match {
      case TwosComplement =>
        data & maxUnsigned
      case Clamping =>
        if (data > maxUnsigned) maxUnsigned
        else if (data < minUnsigned) minUnsigned
        else data
    }
  }

  def truncSInt(data: Int, width: Int, truncType: TruncationType = TwosComplement): Int = {
    require(width > 0 && width <= 32, "Width must be a positive integer")

    val maxUnsigned = (BigInt(1) << width) - 1
    val minSigned = - (BigInt(1) << (width - 1))
    val maxSigned = (BigInt(1) << (width - 1)) - 1

    truncType match {
      case TwosComplement =>
        (((data - minSigned) & maxUnsigned) + minSigned).toInt
      case Clamping =>
        if (data < minSigned) minSigned.toInt
        else if (data > maxSigned) maxSigned.toInt
        else data
    }
  }

  def truncUInt(data: Int, width: Int, truncType: TruncationType = TwosComplement): Int = {
    require(width > 0 && width <= 32, "Width must be a positive integer")

    val minUnsigned = BigInt(0)
    val maxUnsigned = (BigInt(1) << width) - 1

    truncType match {
      case TwosComplement =>
        (data & maxUnsigned).toInt
      case Clamping =>
        if (data > maxUnsigned) maxUnsigned.toInt
        else if (data < minUnsigned) minUnsigned.toInt
        else data
    }
  }

  def randomUBigInt(random: Random, width: Int): BigInt = {
    if (width <= 0) {
      throw new IllegalArgumentException("Width must be a positive integer")
    }
    val max_value = BigInt(2).pow(width) - 1
    BigInt(random.nextLong()).abs % (max_value + 1)
  }

  def randomUBigInt(width: Int): BigInt = {
    if (width <= 0) {
      throw new IllegalArgumentException("Width must be a positive integer")
    }
    val max_value = BigInt(2).pow(width) - 1
    BigInt(Random.nextLong()).abs % (max_value + 1)
  }

  def randomSBigInt(random: Random, width: Int): BigInt = {
    if (width <= 0) {
      throw new IllegalArgumentException("Width must be a positive integer")
    }
    val max_positive = BigInt(2).pow(width - 1) - 1
    val min_negative = -BigInt(2).pow(width - 1)
    val range = max_positive - min_negative + 1
    BigInt(random.nextLong()).abs % range + min_negative
  }

  def randomSBigInt(width: Int): BigInt = {
    if (width <= 0) {
      throw new IllegalArgumentException("Width must be a positive integer")
    }
    val max_positive = BigInt(2).pow(width - 1) - 1
    val min_negative = -BigInt(2).pow(width - 1)
    val range = max_positive - min_negative + 1
    BigInt(Random.nextLong()).abs % range + min_negative
  }

  def randomUInt(random: Random, width: Int): Int = {
    if (width <= 0 || width > 31) {
      throw new IllegalArgumentException("Width must be a positive integer and less than 32")
    }
    val max_value = (1 << width) - 1
    random.nextInt(max_value + 1)
  }

  def randomUInt(width: Int): Int = {
    if (width <= 0 || width > 31) {
      throw new IllegalArgumentException("Width must be a positive integer and less than 32")
    }
    val max_value = (1 << width) - 1
    Random.nextInt(max_value + 1)
  }

  def randomSInt(random: Random, width: Int): Int = {
    if (width <= 0 || width > 31) {
      throw new IllegalArgumentException("Width must be a positive integer and less than 32")
    }
    val max_positive = (1 << (width - 1)) - 1
    val min_negative = -(1 << (width - 1))
    val range = max_positive.toLong - min_negative.toLong + 1
    // Need to handle the conversion carefully to avoid overflow
    (random.nextLong().abs % range + min_negative).toInt
  }

  def randomSInt(width: Int): Int = {
    if (width <= 0 || width > 31) {
      throw new IllegalArgumentException("Width must be a positive integer and less than 32")
    }
    val max_positive = (1 << (width - 1)) - 1
    val min_negative = -(1 << (width - 1))
    val range = max_positive.toLong - min_negative.toLong + 1
    // Need to handle the conversion carefully to avoid overflow
    (Random.nextLong().abs % range + min_negative).toInt
  }

  def randomPick[T](random: Random, chance: Double, value1: T, value2: T): T = {
    require(chance >= 0.0 && chance <= 1.0, "Chance must be between 0.0 and 1.0")
    if (random.nextDouble() < chance) value1 else value2
  }

  def randomPick[T](chance: Double, value1: T, value2: T): T = {
    require(chance >= 0.0 && chance <= 1.0, "Chance must be between 0.0 and 1.0")
    if (Random.nextDouble() < chance) value1 else value2
  }

  def seq2Int(binarySeq: Seq[Int], unsigned: Boolean = false): Int = {
    // Verify all elements are binary (0 or 1)
    if (binarySeq.exists(bit => bit != 0 && bit != 1)) {
      throw new IllegalArgumentException("Seq contains elements other than 0 or 1")
    }
    if (unsigned) {
      binarySeq.reverse.foldLeft(0)((acc, bit) => (acc << 1) | bit)
    } else {
      val signBit = binarySeq.last
      val temp = binarySeq.init.reverse.foldLeft(0)((acc, bit) => (acc << 1) | bit)
      (-signBit << (binarySeq.length - 1)) | temp
    }
  }

  def seq2BigInt(binarySeq: Seq[Int], unsigned: Boolean = false): BigInt = {
    // Verify all elements are binary (0 or 1)
    if (binarySeq.exists(bit => bit != 0 && bit != 1)) {
      throw new IllegalArgumentException("Seq contains elements other than 0 or 1")
    }
    if (unsigned) {
      binarySeq.reverse.foldLeft(BigInt(0))((acc, bit) => (acc << 1) | bit)
    } else {
      val signBit = BigInt(binarySeq.last)
      val temp = binarySeq.init.reverse.foldLeft(BigInt(0))((acc, bit) => (acc << 1) | bit)
      (-signBit << (binarySeq.length - 1)) | temp
    }
  }

  def int2Seq(value: Int, length: Int, unsigned: Boolean = false): Seq[Int] = {
    if (!unsigned && value < 0) {
      val twosComplement = value & ((1 << length) - 1)
      (0 until length).map(i => (twosComplement >> i) & 1)
    } else {
      if (value < 0) throw new IllegalArgumentException("Negative values are not allowed in unsigned mode")
      (0 until length).map(i => (value >> i) & 1)
    }
  }

  def bigInt2Seq(value: BigInt, length: Int, unsigned: Boolean = false): Seq[Int] = {
    if (!unsigned && value < 0) {
      val twosComplement = value & ((BigInt(1) << length) - 1)
      (0 until length).map(i => ((twosComplement >> i) & 1).toInt)
    } else {
      if (value < 0) throw new IllegalArgumentException("Negative values are not allowed in unsigned mode")
      (0 until length).map(i => ((value >> i) & 1).toInt)
    }
  }

  def readSeqFromBinaryFile(path: String): (Seq[Int], Seq[Int]) = {
    val file = new File(path)
    val absoluteFilePath = if (file.isAbsolute) path else file.getAbsolutePath

    val bytes = Files.readAllBytes(Paths.get(absoluteFilePath))
    val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

    val ndims = buffer.getInt
    val dims = Seq.fill(ndims)(buffer.getInt)
    val dataSize = dims.product
    val data = Seq.fill(dataSize)(buffer.getInt)

    (dims, data)
  }

  def read5DimIntArrayFromBinaryFile(path: String): Array[Array[Array[Array[Array[Int]]]]] = {
    val (dims, data) = readSeqFromBinaryFile(path)
    if (dims.length != 5) throw new IllegalArgumentException("The first dimension must be 5")
    seqReshape(data, dims).asInstanceOf[Seq[Seq[Seq[Seq[Seq[Int]]]]]].
      map(_.map(_.map(_.map(_.toArray).toArray).toArray).toArray).toArray
  }

  def read4DimIntArrayFromBinaryFile(path: String): Array[Array[Array[Array[Int]]]] = {
    val (dims, data) = readSeqFromBinaryFile(path)
    if (dims.length != 4) throw new IllegalArgumentException("The first dimension must be 4")
    seqReshape(data, dims).asInstanceOf[Seq[Seq[Seq[Seq[Int]]]]].
      map(_.toArray.map(_.toArray.map(_.toArray))).toArray
  }

  def read4DimIntSeqFromBinaryFile(path: String): Seq[Seq[Seq[Seq[Int]]]] = {
    val (dims, data) = readSeqFromBinaryFile(path)
    if (dims.length != 4) throw new IllegalArgumentException("The first dimension must be 4")
    seqReshape(data, dims).asInstanceOf[Seq[Seq[Seq[Seq[Int]]]]]
  }

  def read1DimIntArrayFromBinaryFile(path: String): Array[Int] = {
    val (dims, data) = readSeqFromBinaryFile(path)
    if (dims.length != 1) throw new IllegalArgumentException("The first dimension must be 1")
    seqReshape(data, dims).asInstanceOf[Seq[Int]].toArray
  }

  def read1DimIntSeqFromBinaryFile(path: String): Seq[Int] = {
    val (dims, data) = readSeqFromBinaryFile(path)
    if (dims.length != 1) throw new IllegalArgumentException("The first dimension must be 1")
    data
  }

  def seqReshape(seq: Seq[Any], dims: Seq[Int]): Seq[Any] = {
    def flattenSeq(s: Seq[Any]): Seq[Any] = s.flatMap {
      case subSeq: Seq[_] => flattenSeq(subSeq)
      case other => Seq(other)
    }

    def helper(flatSeq: Seq[Any], dims: Seq[Int]): Seq[Any] = {
      dims match {
        case Seq() => flatSeq
        case Seq(len) => flatSeq
        case _ =>
          val groupSize = flatSeq.length / dims.head
          flatSeq.grouped(groupSize).toList.map(subSeq => helper(subSeq, dims.tail))
      }
    }

    val flatSeq = flattenSeq(seq)
    helper(flatSeq, dims)
  }

  def saveSeq(data: Seq[Any], filePath: String): Unit = {
    val oos = new ObjectOutputStream(new FileOutputStream(filePath))
    try {
      oos.writeObject(data)
    } finally {
      oos.close()
    }
  }

  def readSeq(filePath: String): Seq[Any] = {
    val ois = new ObjectInputStream(new FileInputStream(filePath))
    try {
      ois.readObject().asInstanceOf[Seq[Any]]
    } finally {
      ois.close()
    }
  }
}