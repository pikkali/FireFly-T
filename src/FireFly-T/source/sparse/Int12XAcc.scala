import spinal.core._
import spinal.lib._
import xilinx.DSP48E2._

import scala.math._
import scala.language.postfixOps

case class Int12XAcc(cascade: Int = 1) extends Component {

  require(cascade >= 1)

  val io = new Bundle {
    val nFirst = in Bool()
    val sel = in Vec(Vec(Bool(), 2), cascade)
    val a = in Vec(Vec(Bits(12 bits), 4), cascade)
    val b = in Vec(Vec(Bits(12 bits), 4), cascade)
    val sum = out Vec(Bits(12 bits), 4)
  }

  import DSP48E2ConfigMode._
  import DSP48E2ConfigABCD._
  import DSP48E2ConfigWXYZ._

  val latency = 2 + (cascade - 1)
  val attrs = (0 until 2).map { x =>
    val attribute = new DSP48E2Attributes
    set_alu_attr(attribute, simd = 4)
    inmode.set_static_inmode_attr(attribute)
    opmode.set_dynamic_opmode_attr(attribute)
    ab_concat.set_ab_concat_attr(attribute, stage = x + 1)
    c.set_c_input_attr(attribute)
    d.set_mute_d_attr(attribute)
    attribute }

  val dsps = (0 until cascade).map(x => new DSP48E2(attrs((x != cascade - 1).toInt)))
  dsps.zipWithIndex.foreach { case (dsp, idx) =>
    inmode.assign_static_inmode_ctrl(dsp)
    inmode.assign_default(dsp)
    opmode.assign_dynamic_opmode_ctrl(dsp)
    if (idx != cascade - 1)
      dsp.CASCDATAIN.P := dsps(idx + 1).CASCDATAOUT.P

    w.w_sel_p(dsp, if (idx == 0) Delay(io.nFirst, cascade - idx - 1) else False)
    x.x_sel_ab(dsp, Delay(io.sel(idx)(0), cascade - idx - 1))
    y.y_sel_c(dsp, Delay(io.sel(idx)(1), cascade - idx - 1))
    z.z_sel_pcin(dsp, Bool(idx != cascade - 1))
    ab_concat.assign_ab_concat_ctrl(dsp, ce = True, stage = 1 + (idx != cascade - 1).toInt)
    c.assign_c_input_ctrl(dsp)
    d.assign_mute_d_ctrl(dsp)

    assign_m_ctrl(dsp)
    assign_p_ctrl(dsp, ce = True, rst = False)


    val AB = io.a(idx).asBits
    dsp.DATAIN.A := Delay(AB.drop(18), max(0, cascade - idx - (1 + (idx != cascade - 1).toInt)))
    dsp.DATAIN.B := Delay(AB.take(18), max(0, cascade - idx - (1 + (idx != cascade - 1).toInt)))
    dsp.DATAIN.C := Delay(io.b(idx).asBits, cascade - idx - 1)
  }

  val P = dsps.head.DATAOUT.P
  io.sum.assignFromBits(P)
}
