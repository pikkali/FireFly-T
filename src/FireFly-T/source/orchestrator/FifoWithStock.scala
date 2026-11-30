import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

case class FifoWithStock[T <: Data](dataType: HardType[T], depth: Int,
                                    stock: Seq[T], latency: Int = 2) extends Component {

  require(latency == 2 || latency == 1, "latency must be 1 or 2")
  require(isPow2(depth), "depth must be power of 2")
  require(stock.length <= depth, "stock length must be less than or equal to depth")

  val io = new Bundle {
    val push = slave(Stream(dataType))
    val pop = master(Stream(dataType))
  }

  noIoPrefix()


  val ioPop = cloneOf(io.pop)
  val ram = Mem(cloneOf(dataType), stock ++ Seq.fill(depth - stock.length)(cloneOf(io.push.payload).getZero))

  val ptr = new Area{
    val doPush, doPop = Bool()
    val nFull, nEmpty = Bool()
    val push = RegInit(U(stock.length % depth, log2Up(depth) bits))
    val pop  = RegInit(U(0, log2Up(depth) bits))

    val arb = new Area {
      val ramDepth = log2Up(depth)
      val ptrDepth = log2Up(depth) + 1
      val emptyTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ramDepth) - 1 + stock.length) {
        incr := doPush
        decr := doPop
        nEmpty := value.msb }
      val fullTracker = new CounterUpDownFMax(1 << ptrDepth, (1 << ptrDepth) - 1 - stock.length) {
        incr := ioPop.fire
        decr := io.push.fire
        nFull := value.msb }
    }

    when (doPush) {
      push := push + 1 }
    when (doPop) {
      pop := pop + 1 }
  }

  val push = new Area {
    io.push.ready := ptr.nFull
    ptr.doPush := io.push.fire

    ram.write(
      address = ptr.push,
      data = io.push.payload,
      enable = io.push.fire
    )
  }

  val pop = new Area{
    val addressGen = Stream(UInt(log2Up(depth) bits))
    addressGen.valid := ptr.nEmpty
    addressGen.payload := ptr.pop
    ptr.doPop := addressGen.fire

    val readArbitration = addressGen.m2sPipe()
    val readPort = ram.readSyncPort
    readPort.cmd := addressGen.toFlowFire

    ioPop << readArbitration.translateWith(readPort.rsp)
    if (latency == 2) {
      io.pop << ioPop.m2sPipe()
    } else {
      io.pop << ioPop
    }
  }
}