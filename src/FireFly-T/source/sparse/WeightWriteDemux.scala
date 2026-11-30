import spinal.core._
import spinal.lib._

import scala.math._
import scala.util.Random
import scala.language.postfixOps


case class WeightWriteDemux(weightDepth: Int, dataWidth: Int, dataTile: Int,
                            writeBatch: Int, writeStep: Int, fifoDepth: Int, initAddr: Int) extends Component {

  val io = new Bundle {
    val input = slave(Stream(Vec(Vec(Bits(dataWidth bits), dataTile), writeBatch)))
    val output = Vec(master(Flow(AddressValuePair(
      UInt(log2Up(weightDepth) bits), Vec(Vec(Bits(dataWidth bits), dataTile), writeBatch)))), writeStep)
    val popReady = in Bool()
    val addrIncr = out Bool()
  }

  noIoPrefix()

  val fifo = StreamFifo(io.input.payloadType, depth = fifoDepth, latency = 2, forFMax = true)
  io.input >> fifo.io.push
  val pop = fifo.io.pop.m2sPipe()

  val sel = UpCounter(writeStep, pop.fire)
  val addr = UpCounter(log2Up(weightDepth) bits, sel.willOverflow) init(initAddr)
  val demux = StreamDemux(pop, sel.value, writeStep)

  io.addrIncr := addr.willEnable
  (io.output, demux).zipped.foreach { (output, demux) =>
    demux.ready := io.popReady
    output.valid := demux.fire
    output.payload.address := addr.value
    output.payload.value := demux.payload
  }
}