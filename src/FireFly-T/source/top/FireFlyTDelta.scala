import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinal.lib.bus.amba4.axis._

import scala.math._
import scala.util.Random
import scala.language.postfixOps


case class FireFlyTDelta(fh: Int, fw: Int, pTs: Int, tCo: Int, pCo: Int,
                         deltaQK: Seq[Int], deltaQKV: Seq[Int]) extends Component {

  assert(deltaQK.length == deltaQKV.length && isPow2(deltaQK.length))

  val io = new Bundle {
    val output = master(Stream(UInt(log2Up(max(deltaQK.max, deltaQKV.max) + 1) bits)))
  }

  noIoPrefix()

  val mem = Mem((deltaQK, deltaQKV).zipped.flatMap(Seq(_, _)).map(
    U(_, log2Up(max(deltaQK.max, deltaQKV.max) + 1) bits)))
  val fMapBndQK = (((fw + 8 - 1) / 8) * fh) - 1
  val fMapBndQKV = ((pCo + 8 - 1) / 8) - 1
  val fMapCntS0 = UpCounter((((fw + 8 - 1) / 8) * fh) * pTs * 2) // 2 indicate tileM
  val fMapCntS1 = DynBndUpCounter(log2Up(max(fMapBndQK, fMapBndQKV)) bits) initUpperBound(fMapBndQK)
  val coCnt = UpCounter(tCo)
  val readAddr, baseAddr = RegInit(U(0, log2Up(deltaQK.length * 2) bits))
  val rCmd = Stream(cloneOf(readAddr))
  io.output << AnyMemReadSync(mem, rCmd).m2sPipe()

  // delta Read Command
  rCmd.valid := True
  rCmd.payload := readAddr
  fMapCntS1.willShift := fMapCntS1.willOverflowIfEna
  fMapCntS1.setBound(Mux(readAddr.lsb, fMapBndQK, fMapBndQKV))
  when (rCmd.fire) {
    fMapCntS0.enable()
    when (fMapCntS0.willOverflowIfEna) {
      fMapCntS1.enable()
      when (fMapCntS1.willOverflowIfEna) {
        readAddr := readAddr + 1
        when (readAddr.lsb) {
          coCnt.enable()
          when (!coCnt.willOverflowIfEna) {
            readAddr := baseAddr
          } otherwise {
            baseAddr := readAddr + 1
          }
        }
      }
    }
  }
}