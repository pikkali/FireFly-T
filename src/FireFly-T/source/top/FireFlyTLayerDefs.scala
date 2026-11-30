import Utils._
import scala.collection.mutable
import spinal.core._
import ProgressBar._

object FireFlyTLayerDefs {
  sealed trait LayerTrait {
    def input: Array[Array[Array[Array[Array[Int]]]]]
    def resInput: Array[Array[Array[Array[Array[Int]]]]]
    def output: Array[Array[Array[Array[Array[Int]]]]]
    def resOutput: Array[Array[Array[Array[Array[Int]]]]]
    def forward(): Unit
    /** Effective dense operations per sample (1 MAC = 2 OPs). */
    def totalOps: Long
  }

  val opType = Map(
    "Conv" -> 0,
    "Attn" -> 1
  )

  case class ConvLayer(
                        // (batch, fhi, fwi, pTs, tCi * pCi)
                        input: Array[Array[Array[Array[Array[Int]]]]],
                        resInput: Array[Array[Array[Array[Array[Int]]]]],
                        // (kh, kw, tCo * tWr * pWr, tCi * pCi)
                        weight: Array[Array[Array[Array[Int]]]],
                        // (tCo * tWr * pWr)
                        bias: Array[Int],
                        thresh: Array[Int],
                        // (batch, fho, fwo, pTs, tCo * tWr * pWr)
                        output: Array[Array[Array[Array[Array[Int]]]]],
                        resOutput: Array[Array[Array[Array[Array[Int]]]]],
                        // Layer parameters
                        op: Int, mp: Int, ri: Int, ro: Int, scale: Int,
                        pTs: Int, fwi: Int, fhi: Int, fwp: Int, fhp: Int,
                        fwo: Int, fho: Int, kw: Int, kh: Int, tCi: Int,
                        pCi: Int, tCo: Int, tWr: Int, pWr: Int,
                        fracWidth: Int, pSumWidth: Int, resWidth: Int
                      ) extends LayerTrait {
    require(op == opType("Conv") && (mp == 0 || mp == 1) && !(mp == 1 && ro == 1))

    def forward(): Unit = {
      feedForward(input, resInput, weight, bias, thresh, output, resOutput,
        op, mp, ri, ro, scale, pTs, fwi, fhi, fwp, fhp, fwo, fho,
        kw, kh, tCi, pCi, tCo, tWr, pWr, fracWidth, pSumWidth, resWidth)
    }

    def totalOps: Long = {
      val outH = (fhp - kh + 1).toLong
      val outW = (fwp - kw + 1).toLong
      val ci = tCi.toLong * pCi
      val co = tCo.toLong * tWr * pWr
      2L * outH * outW * kh * kw * ci * co * pTs
    }
  }

  case class AttnLayer(
                        // (batch, fhi, fwi, pTs, tCi * pCi)
                        input: Array[Array[Array[Array[Array[Int]]]]],
                        resInput: Array[Array[Array[Array[Array[Int]]]]],
                        // (kh, kw, tCo * tWr * pWr, tCi * pCi)
                        weightQ: Array[Array[Array[Array[Int]]]],
                        weightK: Array[Array[Array[Array[Int]]]],
                        weightV: Array[Array[Array[Array[Int]]]],
                        // (tCo * tWr * pWr)
                        biasQ: Array[Int],
                        biasK: Array[Int],
                        biasV: Array[Int],
                        threshQ: Array[Int],
                        threshK: Array[Int],
                        threshV: Array[Int],
                        // Binary attention thresholds
                        deltaQK: Int,
                        deltaQKV: Int,
                        // (batch, fho, fwo, pTs, tCo * tWr * pWr)
                        output: Array[Array[Array[Array[Array[Int]]]]],
                        resOutput: Array[Array[Array[Array[Array[Int]]]]],
                        attnQ: Array[Array[Array[Array[Array[Int]]]]],
                        attnK: Array[Array[Array[Array[Array[Int]]]]],
                        attnV: Array[Array[Array[Array[Array[Int]]]]],
                        // (batch, fho * fwo, fho * fwo, pTs, tCo)
                        attnQK: Array[Array[Array[Array[Array[Int]]]]],
                        // Layer parameters
                        op: Int, mp: Int, ri: Int, ro: Int, pTs: Int,
                        fwi: Int, fhi: Int, fwp: Int, fhp: Int, fwo: Int,
                        fho: Int, kw: Int, kh: Int, tCi: Int, pCi: Int,
                        tCo: Int, tWr: Int, pWr: Int, pSumWidth: Int, resWidth: Int
                      ) extends LayerTrait {
    require(op == opType("Attn") && mp == 0 && ri == 0 && ro == 0)

    def forward(): Unit = {
      feedForward(input, resInput, weightQ, biasQ, threshQ, attnQ, resOutput, op, mp, ri, ro, 1,
        pTs, fwi, fhi, fwp, fhp, fwo, fho, kw, kh, tCi, pCi, tCo, tWr, pWr, 0, pSumWidth, resWidth)
      feedForward(input, resInput, weightK, biasK, threshK, attnK, resOutput, op, mp, ri, ro, 1,
        pTs, fwi, fhi, fwp, fhp, fwo, fho, kw, kh, tCi, pCi, tCo, tWr, pWr, 0, pSumWidth, resWidth)
      feedForward(input, resInput, weightV, biasV, threshV, attnV, resOutput, op, mp, ri, ro, 1,
        pTs, fwi, fhi, fwp, fhp, fwo, fho, kw, kh, tCi, pCi, tCo, tWr, pWr, 0, pSumWidth, resWidth)
      selfAttentionQK(attnQ, attnK, attnQK, deltaQK, pTs, fwo, fho, tCo, tWr, pWr, pSumWidth)
      selfAttentionQKV(attnQK, attnV, output, deltaQKV, pTs, fwo, fho, tCo, tWr, pWr, pSumWidth)
    }

    def totalOps: Long = {
      val seqLen = fho.toLong * fwo
      val ci = tCi.toLong * pCi
      val co = tCo.toLong * tWr * pWr
      val qkvProjOps = 3L * 2L * seqLen * kh * kw * ci * co * pTs
      val attnMatmulOps = 2L * 2L * seqLen * seqLen * co * pTs
      qkvProjOps + attnMatmulOps
    }
  }

  case class SPSLayer(conv: Seq[ConvLayer]) extends LayerTrait {
    def input: Array[Array[Array[Array[Array[Int]]]]] = conv.head.input
    def resInput: Array[Array[Array[Array[Array[Int]]]]] = conv.head.resInput
    def output: Array[Array[Array[Array[Array[Int]]]]] = conv.last.output
    def resOutput: Array[Array[Array[Array[Array[Int]]]]] = conv.last.resOutput

    def forward(): Unit = {
      conv.indices.foreach { c =>
        printProgress(c, conv.length, "[SPS Layer]")
        conv(c).forward()
        if (c < conv.length - 1) {
          conv(c).output.copyToArray(conv(c + 1).input)
          conv(c).resOutput.copyToArray(conv(c + 1).resInput)
        }
      }
    }

    def totalOps: Long = conv.map(_.totalOps).sum
  }

  case class SSALayer(block: Seq[(AttnLayer, Seq[ConvLayer])]) extends LayerTrait {
    val attn = block.map(_._1)
    val conv = block.map(_._2)
    def input: Array[Array[Array[Array[Array[Int]]]]] = attn.head.input
    def resInput: Array[Array[Array[Array[Array[Int]]]]] = attn.head.resInput
    def output: Array[Array[Array[Array[Array[Int]]]]] = conv.last.last.output
    def resOutput: Array[Array[Array[Array[Array[Int]]]]] = conv.last.last.resOutput

    def forward(): Unit = {
      block.indices.foreach { b =>
        printProgress(b, block.length, "[SSA Layer]")
        attn(b).forward()
        attn(b).output.copyToArray(conv(b).head.input)
        attn(b).resOutput.copyToArray(conv(b).head.resInput)
        conv(b).indices.foreach { c =>
          conv(b)(c).forward()
          if (c < conv(b).length - 1) {
            conv(b)(c).output.copyToArray(conv(b)(c + 1).input)
            conv(b)(c).resOutput.copyToArray(conv(b)(c + 1).resInput)
          }
        }
        if (b < block.length - 1) {
          conv(b).last.output.copyToArray(attn(b + 1).input)
          conv(b).last.resOutput.copyToArray(attn(b + 1).resInput)
        }
      }
    }

    def totalOps: Long = attn.map(_.totalOps).sum + conv.flatten.map(_.totalOps).sum
  }

  /**
   * Bit-exact software reference for sparse convolution / linear projection + LIF neuron dynamics.
   */
  def feedForward(input: Array[Array[Array[Array[Array[Int]]]]],
                  resInput: Array[Array[Array[Array[Array[Int]]]]],
                  weight: Array[Array[Array[Array[Int]]]],
                  bias: Array[Int], thresh: Array[Int],
                  output: Array[Array[Array[Array[Array[Int]]]]],
                  resOutput: Array[Array[Array[Array[Array[Int]]]]],
                  op: Int, mp: Int, ri: Int, ro: Int, scale: Int, pTs: Int,
                  fwi: Int, fhi: Int, fwp: Int, fhp: Int, fwo: Int, fho: Int,
                  kw: Int, kh: Int, tCi: Int, pCi: Int, tCo: Int, tWr: Int,
                  pWr: Int, fracWidth: Int, pSumWidth: Int, resWidth: Int): Unit = {
    if (ri == 0 && ro == 0)
      resInput.copyToArray(resOutput)

    val padH = (fhp - fhi) / 2
    val padW = (fwp - fwi) / 2
    val outH = fhp - kh + 1
    val outW = fwp - kw + 1
    val chPerTile = tWr * pWr
    val totalCo = tCo * chPerTile
    val totalCi = tCi * pCi

    // Reusable scratch buffers to avoid inner-loop heap allocations
    val nzIdx = Array.ofDim[Int](kh, kw, pTs, totalCi)
    val nzLen = Array.ofDim[Int](kh, kw, pTs)
    val pSum = Array.ofDim[Int](pTs, totalCo)

    var ba = 0
    while (ba < input.length) {
      var fy = 0
      while (fy < outH) {
        var fx = 0
        while (fx < outW) {
          // 1. Collect non-zero spike channel indices once per output pixel
          var ky = 0
          while (ky < kh) {
            val iy = fy + ky - padH
            val validY = iy >= 0 && iy < fhi
            var kx = 0
            while (kx < kw) {
              val ix = fx + kx - padW
              if (validY && ix >= 0 && ix < fwi) {
                val pix = input(ba)(iy)(ix)
                var pt = 0
                while (pt < pTs) {
                  val vec = pix(pt)
                  val dst = nzIdx(ky)(kx)(pt)
                  var cnt = 0
                  var c = 0
                  while (c < totalCi) {
                    if (vec(c) == 1) {
                      dst(cnt) = c
                      cnt += 1
                    }
                    c += 1
                  }
                  nzLen(ky)(kx)(pt) = cnt
                  pt += 1
                }
              } else {
                var pt = 0
                while (pt < pTs) {
                  nzLen(ky)(kx)(pt) = 0
                  pt += 1
                }
              }
              kx += 1
            }
            ky += 1
          }

          // 2. Initialize partial sums (zero or residual input)
          var pt = 0
          while (pt < pTs) {
            val pRow = pSum(pt)
            if (ri == 0) {
              java.util.Arrays.fill(pRow, 0)
            } else {
              System.arraycopy(resInput(ba)(fy)(fx)(pt), 0, pRow, 0, totalCo)
            }
            pt += 1
          }

          // 3. Sparse weight accumulation
          ky = 0
          while (ky < kh) {
            var kx = 0
            while (kx < kw) {
              val wK = weight(ky)(kx)
              var pt2 = 0
              while (pt2 < pTs) {
                val cnt = nzLen(ky)(kx)(pt2)
                if (cnt > 0) {
                  val idxArr = nzIdx(ky)(kx)(pt2)
                  val pRow = pSum(pt2)
                  var oc = 0
                  while (oc < totalCo) {
                    val wRow = wK(oc)
                    var acc = pRow(oc)
                    var k = 0
                    while (k < cnt) {
                      acc += wRow(idxArr(k))
                      k += 1
                    }
                    pRow(oc) = acc
                    oc += 1
                  }
                }
                pt2 += 1
              }
              kx += 1
            }
            ky += 1
          }

          // 4. LIF neuron dynamics, optional 2x2 max-pooling, and optional residual quantization
          val outPix = if (mp == 0) output(ba)(fy)(fx) else output(ba)(fy / 2)(fx / 2)
          val resOutPix = if (ro == 1) resOutput(ba)(fy)(fx) else null

          var oc = 0
          while (oc < totalCo) {
            val bVal = bias(oc)
            val tVal = thresh(oc)
            var lastSpikeTs = 0
            var t = 0
            while (t < pTs) {
              var vAcc = 0
              var s = lastSpikeTs
              while (s <= t) {
                vAcc += truncSInt((pSum(s)(oc) + bVal) >> 1, pSumWidth) >> (t - s)
                s += 1
              }
              val vMem = truncSInt(vAcc, pSumWidth)
              val fired = vMem > tVal
              if (fired) lastSpikeTs = t + 1
              if (mp == 0) {
                outPix(t)(oc) = if (fired) 1 else 0
              } else if (fired) {
                outPix(t)(oc) |= 1
              }
              if (ro == 1) {
                resOutPix(t)(oc) = truncSInt(((pSum(t)(oc) + bVal) * scale) >> fracWidth, resWidth)
              }
              t += 1
            }
            oc += 1
          }

          fx += 1
        }
        fy += 1
      }
      ba += 1
    }
  }

  def selfAttentionQK(attnQ: Array[Array[Array[Array[Array[Int]]]]],
                      attnK: Array[Array[Array[Array[Array[Int]]]]],
                      attnQK: Array[Array[Array[Array[Array[Int]]]]],
                      deltaQK: Int, pTs: Int, fwo: Int, fho: Int,
                      tCo: Int, tWr: Int, pWr: Int, pSumWidth: Int): Unit = {
    val batch = attnQ.length
    assert(batch == attnK.length && batch == attnQK.length)
    val headDim = tWr * pWr
    for {
      ba <- 0 until batch
      fyq <- 0 until fho
      fxq <- 0 until fwo
      fyk <- 0 until fho
      fxk <- 0 until fwo
      pt <- 0 until pTs
      co <- 0 until tCo
    } {
      val qVec = attnQ(ba)(fyq)(fxq)(pt)
      val kVec = attnK(ba)(fyk)(fxk)(pt)
      val base = co * headDim
      var sum = 0
      var d = 0
      while (d < headDim) {
        sum += qVec(base + d) * kVec(base + d)
        d += 1
      }
      attnQK(ba)(fyq * fwo + fxq)(fyk * fwo + fxk)(pt)(co) =
        if (truncUInt(sum, pSumWidth) >= deltaQK) 1 else 0
    }
  }

  def selfAttentionQKV(attnQK: Array[Array[Array[Array[Array[Int]]]]],
                       attnV: Array[Array[Array[Array[Array[Int]]]]],
                       attnQKV: Array[Array[Array[Array[Array[Int]]]]],
                       deltaQKV: Int, pTs: Int, fwo: Int, fho: Int,
                       tCo: Int, tWr: Int, pWr: Int, pSumWidth: Int): Unit = {
    val batch = attnQK.length
    assert(batch == attnV.length && batch == attnQKV.length)
    val headDim = tWr * pWr
    for {
      ba <- 0 until batch
      fyv <- 0 until fho
      fxv <- 0 until fwo
      pt <- 0 until pTs
      co <- 0 until tCo
    } {
      val qkRow = attnQK(ba)(fyv * fwo + fxv)
      val outVec = attnQKV(ba)(fyv)(fxv)(pt)
      val base = co * headDim
      var d = 0
      while (d < headDim) {
        var sum = 0
        var fyk = 0
        while (fyk < fho) {
          var fxk = 0
          while (fxk < fwo) {
            if (qkRow(fyk * fwo + fxk)(pt)(co) != 0) {
              sum += attnV(ba)(fyk)(fxk)(pt)(base + d)
            }
            fxk += 1
          }
          fyk += 1
        }
        outVec(base + d) = if (truncUInt(sum, pSumWidth) >= deltaQKV) 1 else 0
        d += 1
      }
    }
  }
}
