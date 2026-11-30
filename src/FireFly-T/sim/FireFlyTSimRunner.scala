import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.sim._

import java.io.{BufferedInputStream, File, FileInputStream, FileOutputStream}
import java.util.zip.GZIPInputStream
import scala.language.postfixOps
import scala.math._
import scala.util.Random
import Utils._
import ProgressBar._
import FireFlyTLayerDefs._

/**
 * Shared simulation harness and network builders for FireFly-T end-to-end verification.
 */
object FireFlyTSimRunner {

  val defaultWidth: FireFlyTWidth = FireFlyTWidth(
    fraction = 4, pSum = 12, residual = 4, weight = 4,
    bias = 8, thresh = 8, conv = 512, attn = 64, axiAddr = 32, axiData = 128
  )

  def defaultConfig(mux: Int = 2, worker: Int = 2): FireFlyTConfig = FireFlyTConfig(
    mux = mux, worker = worker, pWw = 2, tWw = 32, pWr = 4, tWr = 16,
    pRw = 4, tRw = 16, pRr = 4, tRr = 16, pTr = 8, tTr = 8, pCi = 16, pTs = 4, pPx = 2
  )

  def defaultDepth(config: FireFlyTConfig): FireFlyTDepth = FireFlyTDepth(
    param = 4, fMapParamBuf = 4, neuronParamBuf = 2,
    im2col = 1024, neuron = 4, weight = 512, weightFifo = 512, pSum = config.tWr,
    residual = 512, maxPool = 4096, conv = 512,
    attnQ = 512, attnK = 512, attnV = 512, attnQK = 1024, attnQKV = 512
  )

  case class CliOptions(
      batch: Int = 1,
      seed: Int = 8,
      paramDir: Option[String] = None,
      paramArchive: Option[String] = None,
      synthetic: Boolean = false,
      inputFireRate: Double = 0.1,
      freqMHz: Double = 300.0,
      emitVerilog: Option[String] = None
  )

  def parseArgs(
      args: Array[String],
      defaultBatch: Int = 1,
      defaultParamArchive: Option[String] = None,
      defaultFireRate: Double = 0.1
  ): CliOptions = {
    var opts = CliOptions(
      batch = defaultBatch,
      paramArchive = defaultParamArchive,
      inputFireRate = defaultFireRate
    )
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--batch" if i + 1 < args.length =>
          opts = opts.copy(batch = args(i + 1).toInt); i += 2
        case "--seed" if i + 1 < args.length =>
          opts = opts.copy(seed = args(i + 1).toInt); i += 2
        case "--param-dir" if i + 1 < args.length =>
          opts = opts.copy(paramDir = Some(args(i + 1)), synthetic = false); i += 2
        case "--synthetic" =>
          opts = opts.copy(synthetic = true); i += 1
        case "--fire-rate" if i + 1 < args.length =>
          opts = opts.copy(inputFireRate = args(i + 1).toDouble); i += 2
        case "--freq-mhz" if i + 1 < args.length =>
          opts = opts.copy(freqMHz = args(i + 1).toDouble); i += 2
        case "--emit-verilog" if i + 1 < args.length =>
          opts = opts.copy(emitVerilog = Some(args(i + 1))); i += 2
        case other =>
          throw new IllegalArgumentException(s"Unknown argument: $other")
      }
    }
    opts
  }

  private def extractTarGz(archivePath: String, destDir: File): File = {
    destDir.mkdirs()
    val gis = new GZIPInputStream(new BufferedInputStream(new FileInputStream(archivePath)))
    try {
      val header = new Array[Byte](512)
      val buf    = new Array[Byte](8192)
      def readFully(dst: Array[Byte], len: Int): Boolean = {
        var off = 0
        while (off < len) {
          val n = gis.read(dst, off, len - off)
          if (n < 0) return false
          off += n
        }
        true
      }
      var done = false
      while (!done && readFully(header, 512)) {
        if (header.forall(_ == 0)) {
          done = true
        } else {
          val name = new String(header, 0, 100, "US-ASCII").takeWhile(_ != 0).trim
          val sizeStr = new String(header, 124, 12, "US-ASCII").takeWhile(c => c != 0 && c != ' ').trim
          val fileSize = if (sizeStr.isEmpty) 0L else java.lang.Long.parseLong(sizeStr, 8)
          val typeFlag = header(156).toChar
          if ((typeFlag == '0' || typeFlag == 0) && name.nonEmpty) {
            val outFile = new File(destDir, new File(name).getName)
            val fos = new FileOutputStream(outFile)
            try {
              var remaining = fileSize
              while (remaining > 0) {
                val n = gis.read(buf, 0, scala.math.min(buf.length.toLong, remaining).toInt)
                if (n < 0) throw new IllegalStateException(s"Unexpected EOF extracting $archivePath")
                fos.write(buf, 0, n)
                remaining -= n
              }
            } finally {
              fos.close()
            }
          } else {
            var remaining = fileSize
            while (remaining > 0) {
              val n = gis.read(buf, 0, scala.math.min(buf.length.toLong, remaining).toInt)
              if (n < 0) remaining = 0 else remaining -= n
            }
          }
          val pad = ((512L - (fileSize % 512L)) % 512L).toInt
          if (pad > 0) readFully(header, pad)
        }
      }
    } finally {
      gis.close()
    }
    destDir
  }

  def resolveParamDir(designName: String, opts: CliOptions): Option[String] = {
    if (opts.synthetic) None
    else if (opts.paramDir.isDefined) opts.paramDir
    else {
      opts.paramArchive.flatMap { archive =>
        val f = new File(archive)
        if (f.exists()) {
          val dest = new File(s"simWorkspace/params/$designName")
          val stamp = new File(dest, ".stamp")
          val needsExtract = !dest.exists() || Option(dest.list()).forall(_.isEmpty) ||
            !stamp.exists() || stamp.lastModified() < f.lastModified()
          if (needsExtract) {
            extractTarGz(archive, dest)
            new FileOutputStream(stamp).close()
          }
          Some(dest.getPath)
        } else {
          None
        }
      }
    }
  }

  def loadOrRandInput(
      paramDir: Option[String],
      batch: Int,
      fhi: Int,
      fwi: Int,
      pTs: Int,
      ci: Int,
      inputFireRate: Double,
      random: Random
  ): Array[Array[Array[Array[Array[Int]]]]] = {
    val realFile = paramDir.map(d => new File(s"$d/input_spike.bin")).filter(_.exists())
    realFile match {
      case Some(f) =>
        val loaded = read5DimIntArrayFromBinaryFile(f.getPath)
        Array.tabulate(batch)(b => loaded(b % loaded.length))
      case None =>
        Array.fill(batch, fhi, fwi, pTs, ci)(randomPick(random, inputFireRate, 1, 0))
    }
  }

  /**
   * Build a Spikingformer (SPS + N x SSA blocks) layer graph.
   *
   * @param spsSpecs      Sequence of (fwi, fhi, fwo, fho, ci, co, mp) for the 4 SPS conv stages.
   * @param attnSize      Spatial size (fw == fh) of the SSA token feature maps (8 for CIFAR, 14 for ImageNet).
   * @param embedDim      Embedding dimension (256 or 512).
   * @param numBlocks     Number of SSA encoder blocks (2, 4, or 8).
   * @param paramDir      Optional directory containing exported quantized .bin parameter files.
   */
  def buildSpikingformer(
      spsSpecs: Seq[(Int, Int, Int, Int, Int, Int, Int)],
      attnSize: Int,
      embedDim: Int,
      numBlocks: Int,
      width: FireFlyTWidth,
      config: FireFlyTConfig,
      batch: Int,
      seed: Int,
      inputFireRate: Double = 0.1,
      paramDir: Option[String] = None
  ): (Seq[LayerTrait], Seq[Int]) = {
    import config._
    val random = new Random(seed)
    val tCoEmbed = embedDim / (tWr * pWr)
    val tCiEmbed = embedDim / pCi
    val mlpDim = embedDim * 4
    val tCoMlp = mlpDim / (tWr * pWr)
    val tCiMlp = mlpDim / pCi

    val (deltaQK, deltaQKV, scale) = paramDir match {
      case Some(dir) =>
        (read1DimIntSeqFromBinaryFile(s"$dir/ssa_attn_equalized_deltaQK.bin"),
         read1DimIntSeqFromBinaryFile(s"$dir/ssa_attn_equalized_deltaQKV.bin"),
         read1DimIntSeqFromBinaryFile(s"$dir/ssa_residual_scale.bin"))
      case None =>
        (Seq.fill(numBlocks)(8), Seq.fill(numBlocks)(16), Seq.fill(numBlocks * 2)(4))
    }

    def loadOrRandWeight(name: String, kh: Int, kw: Int, co: Int, ci: Int): Array[Array[Array[Array[Int]]]] =
      paramDir.map(d => read4DimIntArrayFromBinaryFile(s"$d/$name.bin"))
        .getOrElse(Array.fill(kh, kw, co, ci)(randomSInt(random, width.weight)))

    def loadOrRandVec(name: String, len: Int, bitWidth: Int, nonNegative: Boolean = false): Array[Int] =
      paramDir.map(d => read1DimIntArrayFromBinaryFile(s"$d/$name.bin"))
        .getOrElse(Array.fill(len)(
          if (nonNegative) randomUInt(random, bitWidth - 1) else randomSInt(random, bitWidth)))

    val spsConvs = spsSpecs.zipWithIndex.map { case ((fwi, fhi, fwo, fho, ci, co, mp), idx) =>
      val isFirst = idx == 0
      val isLast = idx == spsSpecs.length - 1
      val inArr = if (isFirst)
        loadOrRandInput(paramDir, batch, fhi, fwi, pTs, ci, inputFireRate, random)
      else
        Array.ofDim[Int](batch, fhi, fwi, pTs, ci)

      ConvLayer(
        input = inArr,
        resInput = Array.ofDim[Int](batch, fhi, fwi, pTs, ci),
        weight = loadOrRandWeight(s"sps_conv_${idx}_weight", 3, 3, co, ci),
        bias = loadOrRandVec(s"sps_conv_${idx}_bias", co, width.bias),
        thresh = loadOrRandVec(s"sps_conv_${idx}_thresh", co, width.thresh, nonNegative = true),
        output = Array.ofDim[Int](batch, fho, fwo, pTs, co),
        resOutput = Array.ofDim[Int](batch, fho, fwo, pTs, co),
        op = opType("Conv"), mp = mp, ri = 0, ro = if (isLast) 1 else 0,
        scale = if (isLast) scale(0) else 1, pTs = pTs,
        fwi = fwi, fhi = fhi, fwp = fwi + 2, fhp = fhi + 2, fwo = fwo, fho = fho,
        kw = 3, kh = 3, tCi = ci / pCi, pCi = pCi, tCo = co / (tWr * pWr),
        tWr = tWr, pWr = pWr,
        fracWidth = if (isLast) width.fraction else 0,
        pSumWidth = width.pSum, resWidth = width.residual
      )
    }

    val ssaBlocks = Seq.tabulate(numBlocks) { blk =>
      val attn = AttnLayer(
        input = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        resInput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        weightQ = loadOrRandWeight(s"ssa_${blk}_attn_q_weight", 1, 1, embedDim, embedDim),
        weightK = loadOrRandWeight(s"ssa_${blk}_attn_k_weight", 1, 1, embedDim, embedDim),
        weightV = loadOrRandWeight(s"ssa_${blk}_attn_v_weight", 1, 1, embedDim, embedDim),
        biasQ = loadOrRandVec(s"ssa_${blk}_attn_q_bias", embedDim, width.bias),
        biasK = loadOrRandVec(s"ssa_${blk}_attn_k_bias", embedDim, width.bias),
        biasV = loadOrRandVec(s"ssa_${blk}_attn_v_bias", embedDim, width.bias),
        threshQ = loadOrRandVec(s"ssa_${blk}_attn_q_thresh", embedDim, width.thresh, nonNegative = true),
        threshK = loadOrRandVec(s"ssa_${blk}_attn_k_thresh", embedDim, width.thresh, nonNegative = true),
        threshV = loadOrRandVec(s"ssa_${blk}_attn_v_thresh", embedDim, width.thresh, nonNegative = true),
        deltaQK = deltaQK(blk),
        deltaQKV = deltaQKV(blk),
        output = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        resOutput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        attnQ = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        attnK = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        attnV = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        attnQK = Array.ofDim[Int](batch, attnSize * attnSize, attnSize * attnSize, pTs, tCoEmbed),
        op = opType("Attn"), mp = 0, ri = 0, ro = 0, pTs = pTs,
        fwi = attnSize, fhi = attnSize, fwp = attnSize, fhp = attnSize,
        fwo = attnSize, fho = attnSize, kw = 1, kh = 1,
        tCi = tCiEmbed, pCi = pCi, tCo = tCoEmbed, tWr = tWr, pWr = pWr,
        pSumWidth = width.pSum, resWidth = width.residual
      )

      val attnProj = ConvLayer(
        input = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        resInput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        weight = loadOrRandWeight(s"ssa_${blk}_attn_conv_weight", 1, 1, embedDim, embedDim),
        bias = loadOrRandVec(s"ssa_${blk}_attn_conv_bias", embedDim, width.bias),
        thresh = loadOrRandVec(s"ssa_${blk}_attn_conv_thresh", embedDim, width.thresh, nonNegative = true),
        output = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        resOutput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        op = opType("Conv"), mp = 0, ri = 1, ro = 1, scale = scale(blk * 2 + 1),
        pTs = pTs, fwi = attnSize, fhi = attnSize, fwp = attnSize, fhp = attnSize,
        fwo = attnSize, fho = attnSize, kw = 1, kh = 1,
        tCi = tCiEmbed, pCi = pCi, tCo = tCoEmbed, tWr = tWr, pWr = pWr,
        fracWidth = width.fraction, pSumWidth = width.pSum, resWidth = width.residual
      )

      val mlpFc1 = ConvLayer(
        input = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        resInput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        weight = loadOrRandWeight(s"ssa_${blk}_mlp_conv_0_weight", 1, 1, mlpDim, embedDim),
        bias = loadOrRandVec(s"ssa_${blk}_mlp_conv_0_bias", mlpDim, width.bias),
        thresh = loadOrRandVec(s"ssa_${blk}_mlp_conv_0_thresh", mlpDim, width.thresh, nonNegative = true),
        output = Array.ofDim[Int](batch, attnSize, attnSize, pTs, mlpDim),
        resOutput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        op = opType("Conv"), mp = 0, ri = 0, ro = 0, scale = 1,
        pTs = pTs, fwi = attnSize, fhi = attnSize, fwp = attnSize, fhp = attnSize,
        fwo = attnSize, fho = attnSize, kw = 1, kh = 1,
        tCi = tCiEmbed, pCi = pCi, tCo = tCoMlp, tWr = tWr, pWr = pWr,
        fracWidth = 0, pSumWidth = width.pSum, resWidth = width.residual
      )

      val isNotLast = blk != numBlocks - 1
      val threshBlk = max(0, min(blk, numBlocks - 2))
      val mlpFc2 = ConvLayer(
        input = Array.ofDim[Int](batch, attnSize, attnSize, pTs, mlpDim),
        resInput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        weight = loadOrRandWeight(s"ssa_${blk}_mlp_conv_1_weight", 1, 1, embedDim, mlpDim),
        bias = loadOrRandVec(s"ssa_${blk}_mlp_conv_1_bias", embedDim, width.bias),
        thresh = loadOrRandVec(s"ssa_${threshBlk}_mlp_conv_1_thresh", embedDim, width.thresh, nonNegative = true),
        output = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        resOutput = Array.ofDim[Int](batch, attnSize, attnSize, pTs, embedDim),
        op = opType("Conv"), mp = 0, ri = 1, ro = if (isNotLast) 1 else 0,
        scale = if (isNotLast) scale(blk * 2 + 2) else 1, pTs = pTs,
        fwi = attnSize, fhi = attnSize, fwp = attnSize, fhp = attnSize,
        fwo = attnSize, fho = attnSize, kw = 1, kh = 1,
        tCi = tCiMlp, pCi = pCi, tCo = tCoEmbed, tWr = tWr, pWr = pWr,
        fracWidth = if (isNotLast) width.fraction else 0,
        pSumWidth = width.pSum, resWidth = width.residual
      )

      (attn, Seq(attnProj, mlpFc1, mlpFc2))
    }

    (Seq(SPSLayer(spsConvs), SSALayer(ssaBlocks)), scale)
  }

  private def flattenConvOrAttn(layer: Seq[LayerTrait]): Seq[Either[ConvLayer, AttnLayer]] =
    layer.flatMap {
      case conv: ConvLayer => Seq(Left(conv))
      case attn: AttnLayer => Seq(Right(attn))
      case sps: SPSLayer   => sps.conv.map(Left(_))
      case ssa: SSALayer   =>
        (ssa.attn, ssa.conv).zipped.flatMap((attn, convSeq) => Right(attn) +: convSeq.map(Left(_)))
    }

  private def computeSparsity(arr: Array[Array[Array[Array[Array[Int]]]]]): Double = {
    var zeros = 0L
    var total = 0L
    for (b <- arr; y <- b; x <- y; t <- x; v <- t) {
      if (v == 0) zeros += 1L
      total += 1L
    }
    if (total == 0) 0.0 else zeros.toDouble / total.toDouble
  }

  /**
   * Run golden software reference, generate Verilog, and execute cycle-accurate Verilator simulation.
   */
  def run(
      designName: String,
      width: FireFlyTWidth,
      depth: FireFlyTDepth,
      config: FireFlyTConfig,
      layer: Seq[LayerTrait],
      scale: Seq[Int],
      batch: Int = 1,
      seed: Int = 8,
      freqMHz: Double = 300.0,
      emitVerilog: Option[String] = None
  ): Unit = {
    import config._

    val flatLayers = flattenConvOrAttn(layer)

    def checkLayerGeometry(fwo: Int, fho: Int, fwp: Int, kh: Int, kw: Int, tCi: Int): Boolean =
      fwo % pPx == 0 && fho % pPx == 0 &&
        kh * kw * tCi >= tWr &&
        depth.im2col > (tCi / pPx) * (fwp * (kh - 1) + kw + pPx - 1)

    require(flatLayers.forall {
      case Left(c)  => checkLayerGeometry(c.fwo, c.fho, c.fwp, c.kh, c.kw, c.tCi)
      case Right(a) => checkLayerGeometry(a.fwo, a.fho, a.fwp, a.kh, a.kw, a.tCi)
    }, "Layer geometry violates FireFly-T buffer/parallelism constraints.")

    val (initWeightDepth, initWeightTCo) = flatLayers.flatMap {
      case Left(c) =>
        assert(c.kh * c.kw * c.tCi <= depth.weight, s"Weight depth ${depth.weight} too small for ConvLayer")
        Seq.fill(c.tCo)((c.kh * c.kw * c.tCi, 1))
      case Right(a) =>
        assert(a.kh * a.kw * a.tCi <= depth.weight, s"Weight depth ${depth.weight} too small for AttnLayer")
        Seq.fill(a.tCo * 3)((a.kh * a.kw * a.tCi, 1))
    }.scanLeft((0, 0)) { case ((accW, accT), (w, t)) => (accW + w, accT + t) }
      .takeWhile { case (w, _) => w <= depth.weight }
      .lastOption
      .getOrElse((0, 0))

    println(s"[$designName] initWeightDepth = $initWeightDepth, initWeightTCo = $initWeightTCo")

    // Pack initial weights into on-chip RAM layout: (tWr * pWr, initWeightDepth, pCi)
    val initWeight = Seq.tabulate(tWr * pWr) { rtrp =>
      flatLayers.flatMap {
        case Left(c) =>
          c.weight.flatten.transpose
            .grouped(tWr * pWr).toSeq.flatMap(_(rtrp))
            .flatMap(_.toSeq.grouped(pCi).toSeq)
        case Right(a) =>
          Seq(a.weightK, a.weightQ, a.weightV).map { w =>
            w.flatten.transpose
              .grouped(tWr * pWr).toSeq.map(_(rtrp))
              .map(_.flatMap(_.toSeq.grouped(pCi).toSeq))
          }.transpose.flatten.flatten
      }.take(initWeightDepth).map(_.map(_ & ((1 << width.weight) - 1)))
    }

    val initBias = flatLayers.flatMap {
      case Left(c)  => c.bias.toSeq
      case Right(a) =>
        Seq(a.biasK, a.biasQ, a.biasV).map(_.toSeq.grouped(tWr * pWr).toSeq).transpose.flatten.flatten
    }

    val initThresh = flatLayers.flatMap {
      case Left(c)  => c.thresh.toSeq
      case Right(a) =>
        Seq(a.threshK, a.threshQ, a.threshV).map(_.toSeq.grouped(tWr * pWr).toSeq).transpose.flatten.flatten
    }

    val initNeuronTCo = depth.neuronParamBuf + depth.param / tTr
    val initDeltaQK = flatLayers.collect { case Right(a) => a.deltaQK } match {
      case Seq() => Seq(0)
      case seq   => seq
    }
    val initDeltaQKV = flatLayers.collect { case Right(a) => a.deltaQKV } match {
      case Seq() => Seq(0)
      case seq   => seq
    }

    val init = FireFlyTInit(initWeight, initBias, initThresh,
      scale, initDeltaQK, initDeltaQKV, initWeightTCo, initNeuronTCo)

    emitVerilog.foreach { outDir =>
      new File(outDir).mkdirs()
      SpinalConfig(targetDirectory = outDir).generateVerilog {
        val dut = FireFlyT(width, depth, init, config, layer)
        dut.setDefinitionName(designName)
        dut
      }
      println(s"[$designName] Generated synthesizable Verilog in $outDir/$designName.v")
      return
    }

    // Execute golden software reference forward pass
    val t0 = System.nanoTime()
    layer.indices.foreach { i =>
      if (i != 0) layer(i - 1).output.copyToArray(layer(i).input)
      layer(i).forward()
    }
    val swMs = (System.nanoTime() - t0) / 1e6
    val avgSparsity = flatLayers.map {
      case Left(c)  => computeSparsity(c.input)
      case Right(a) => computeSparsity(a.input)
    }.sum / flatLayers.length
    println(f"[$designName] Golden reference done in $swMs%.1f ms | Mean input sparsity = ${avgSparsity * 100}%.2f%%")

    def transformInputFMap(fmap: Array[Array[Array[Array[Int]]]],
                           fhi: Int, fwi: Int, tCi: Int): Seq[BigInt] =
      for {
        fy <- 0 until fhi
        fx <- 0 until fwi
        ci <- 0 until tCi / pPx
      } yield {
        seq2BigInt(fmap(fy)(fx).toSeq.map(_.slice(ci * pPx * pCi, (ci + 1) * pPx * pCi)
          .toSeq.grouped(pCi).toSeq).transpose.flatten.flatten, unsigned = true)
      }

    def transformOutputFMap(fmap: Array[Array[Array[Array[Int]]]],
                            fho: Int, fwo: Int, tCo: Int): Seq[Seq[Seq[Seq[Int]]]] =
      for {
        tc <- 0 until tCo
        fy <- 0 until fho
        fx <- 0 until fwo
        co <- 0 until tWr * pWr / pCi / pPx
      } yield {
        fmap(fy)(fx).toSeq
          .map(_.slice(tc * tWr * pWr + co * pCi * pPx, tc * tWr * pWr + (co + 1) * pCi * pPx)
            .toSeq.grouped(pCi).toSeq).transpose
      }

    def transformWeight(w: Array[Array[Array[Array[Int]]]],
                        kh: Int, kw: Int, tCo: Int, tCi: Int): Seq[Seq[BigInt]] =
      for (co <- 0 until tCo) yield {
        for {
          ky <- 0 until kh
          kx <- 0 until kw
          ci <- 0 until tCi
          tw <- 0 until tWw
        } yield {
          seq2BigInt((for {
            pw <- 0 until pWw
            pc <- 0 until pCi
          } yield {
            int2Seq(w(ky)(kx)((co * tWw + tw) * pWw + pw)(ci * pCi + pc),
              width.weight, unsigned = false)
          }).flatten, unsigned = true)
        }
      }

    def transformResFMap(resFMap: Array[Array[Array[Array[Int]]]],
                         fh: Int, fw: Int, tCo: Int, tRwr: Int, pRwr: Int): Seq[Seq[Seq[Seq[Seq[Int]]]]] = {
      assert(resFMap(0)(0)(0).length == tCo * tRwr * pRwr)
      for (co <- 0 until tCo) yield {
        for {
          fy <- 0 until fh
          fx <- 0 until fw / pPx
          wt <- 0 until tRwr
        } yield {
          for (px <- 0 until pPx) yield {
            for (pt <- 0 until pTs) yield {
              for (wp <- 0 until pRwr) yield {
                resFMap(fy)(fx * pPx + px)(pt)((co * tRwr + wt) * pRwr + wp)
              }
            }
          }
        }
      }
    }

    val inputFMap = Seq.tabulate(batch)(ba =>
      flatLayers.map {
        case Left(c)  => transformInputFMap(c.input(ba), c.fhi, c.fwi, c.tCi)
        case Right(a) => transformInputFMap(a.input(ba), a.fhi, a.fwi, a.tCi)
      }).flatten

    val outputFMap = Seq.tabulate(batch)(ba =>
      flatLayers.map {
        case Left(c)  => transformOutputFMap(c.output(ba), c.fho, c.fwo, c.tCo)
        case Right(a) => transformOutputFMap(a.output(ba), a.fho, a.fwo, a.tCo)
      }).flatten

    val inputWeight = flatLayers.flatMap {
      case Left(c) => transformWeight(c.weight, c.kh, c.kw, c.tCo, c.tCi)
      case Right(a) =>
        (0 until a.tCo).flatMap { co =>
          Seq(a.weightK, a.weightQ, a.weightV).flatMap { w =>
            transformWeight(
              w.map(_.map(_.slice(co * tWw * pWw, (co + 1) * tWw * pWw))),
              a.kh, a.kw, 1, a.tCi)
          }
        }
    }

    val inputNeuron = (initBias.grouped(pTr).toSeq, initThresh.grouped(pTr).toSeq).zipped.map {
      (bias, thresh) =>
        seq2BigInt((bias, thresh).zipped.flatMap { (b, t) =>
          int2Seq(b, width.bias, unsigned = false) ++ int2Seq(t, width.thresh, unsigned = false)
        }, unsigned = true)
    }

    val resInFMap = Seq.tabulate(batch)(ba =>
      flatLayers.collect {
        case Left(c) if c.ri == 1 => transformResFMap(c.resInput(ba), c.fho, c.fwo, c.tCo, tRr, pRr)
      }.flatten).flatten

    val resOutFMap = Seq.tabulate(batch)(ba =>
      flatLayers.collect {
        case Left(c) if c.ro == 1 => transformResFMap(c.resOutput(ba), c.fho, c.fwo, c.tCo, tRw, pRw)
      }.flatten).flatten

    val totalOpsPerSample = layer.map(_.totalOps).sum

    SimConfig
      .addRtl("data/sim/DSP48E2.v")
      .addRtl("data/sim/SimpleDualPortRam.v")
      .allOptimisation
      .compile {
        val dut = FireFlyT(width, depth, init, config, layer)
        dut.setDefinitionName(designName)
        dut
      }
      .doSim(seed = seed) { dut =>
        dut.clockDomain.forkStimulus(period = 10)
        SimTimeout(1000000000L)

        // Input feature map driver
        val inputCnt = CascadeCounter(
          Seq.fill(batch)(flatLayers.map {
            case Left(c)  => Seq(c.tCi / pPx * c.fwi * c.fhi, c.tCo)
            case Right(a) => Seq(a.tCi / pPx * a.fwi * a.fhi, a.tCo * 3)
          }).flatten
        )
        StreamMonitor(dut.io.fMapInput, dut.clockDomain) { _ => inputCnt.increment() }
        StreamDriver(dut.io.fMapInput, dut.clockDomain) { payload =>
          if (!inputCnt.getOvfl) {
            val Seq(cifxfy, _, bafn) = inputCnt.getValue
            payload.data #= inputFMap(bafn)(cifxfy)
            payload.keep #= (BigInt(1) << payload.keep.getWidth) - 1
            payload.last #= (cifxfy == inputFMap(bafn).length - 1)
            true
          } else {
            payload.randomize()
            false
          }
        }.setFactor(1f)

        // Residual input/output streams
        var resInTCoIdx, resInIdx, resOutTCoIdx, resOutIdx = 0
        StreamMonitor(dut.io.resInput, dut.clockDomain) { _ =>
          resInIdx += 1
          if (resInIdx >= resInFMap(resInTCoIdx).length) {
            resInTCoIdx += 1
            resInIdx = 0
          }
        }
        StreamDriver(dut.io.resInput, dut.clockDomain) { payload =>
          if (resInTCoIdx < resInFMap.length) {
            payload.data #= seq2BigInt(resInFMap(resInTCoIdx)(resInIdx)
              .flatMap(_.flatMap(_.flatMap(int2Seq(_, width.residual, unsigned = false)))), unsigned = true)
            payload.keep #= (BigInt(1) << payload.keep.getWidth) - 1
            payload.last #= (resInIdx == resInFMap(resInTCoIdx).length - 1)
            true
          } else {
            payload.randomize()
            false
          }
        }.setFactor(1f)

        StreamReadyRandomizer(dut.io.resOutput, dut.clockDomain).setFactor(1f)
        StreamMonitor(dut.io.resOutput, dut.clockDomain) { payload =>
          val binarySeq = bigInt2Seq(payload.data.toBigInt, width.axiData, unsigned = true)
            .grouped(width.residual).toSeq.map(seq2Int(_, unsigned = false))
          for {
            px <- 0 until pPx
            pt <- 0 until pTs
            wp <- 0 until pRw
          } {
            val ref = resOutFMap(resOutTCoIdx)(resOutIdx)(px)(pt)(wp)
            val got = binarySeq((px * pTs + pt) * pRw + wp)
            assert(got == ref, s"resOut mismatch at tCo=$resOutTCoIdx idx=$resOutIdx " +
              s"px=$px pt=$pt wp=$wp: ref=$ref got=$got")
          }
          assert(payload.keep.toBigInt == (BigInt(1) << payload.keep.getWidth) - 1)
          assert(payload.last.toBoolean == (resOutIdx == resOutFMap(resOutTCoIdx).length - 1))
          resOutIdx += 1
          if (resOutIdx >= resOutFMap(resOutTCoIdx).length) {
            resOutIdx = 0
            resOutTCoIdx += 1
          }
        }

        // Parameter (weight + bias/threshold) stream
        val tCoSum = flatLayers.map {
          case Left(c)  => c.tCo
          case Right(a) => a.tCo * 3
        }.sum

        var neuronBatchIdx, weightBatchIdx = 0
        var neuronIdx = min(tCoSum, depth.neuronParamBuf) * tTr +
          min(depth.neuron, max(0, tCoSum - depth.neuronParamBuf) * tTr)
        var neuronTCoIdx = neuronIdx / tTr
        var weightTCoIdx = initWeightTCo
        var weightIdx = 0

        StreamMonitor(dut.io.paramInput, dut.clockDomain) { _ =>
          if (neuronTCoIdx <= weightTCoIdx && neuronBatchIdx <= weightBatchIdx) {
            neuronIdx += 1
            neuronTCoIdx = neuronIdx / tTr
            if (neuronIdx >= tCoSum * tTr) {
              neuronBatchIdx += 1
              neuronIdx = 0
              neuronTCoIdx = 0
            }
          } else {
            weightIdx += 1
            if (weightIdx >= inputWeight(weightTCoIdx).length) {
              weightTCoIdx += 1
              weightIdx = 0
              if (weightTCoIdx >= inputWeight.length) {
                weightBatchIdx += 1
                weightTCoIdx = 0
              }
            }
          }
        }
        StreamDriver(dut.io.paramInput, dut.clockDomain) { payload =>
          if (neuronTCoIdx <= weightTCoIdx && neuronBatchIdx <= weightBatchIdx) {
            if (neuronBatchIdx < batch) {
              payload.data #= inputNeuron(neuronIdx)
              payload.last #= ((neuronIdx % tTr) == tTr - 1)
              payload.keep #= (BigInt(1) << payload.keep.getWidth) - 1
              true
            } else {
              payload.randomize()
              false
            }
          } else {
            if (weightBatchIdx < batch) {
              payload.data #= inputWeight(weightTCoIdx)(weightIdx)
              payload.last #= (weightIdx == inputWeight(weightTCoIdx).length - 1)
              payload.keep #= (BigInt(1) << payload.keep.getWidth) - 1
              true
            } else {
              payload.randomize()
              false
            }
          }
        }.setFactor(1f)

        // Output feature map bit-exact monitor
        val outputCnt = CascadeCounter(
          Seq.fill(batch)(flatLayers.map {
            case Left(c)  => Seq(tWr * pWr / pCi / pPx * c.fwo * c.fho * c.tCo)
            case Right(a) => Seq(tWr * pWr / pCi / pPx * a.fwo * a.fho * a.tCo)
          }).flatten
        )
        StreamReadyRandomizer(dut.io.fMapOutput, dut.clockDomain).setFactor(1f)
        StreamMonitor(dut.io.fMapOutput, dut.clockDomain) { payload =>
          val Seq(cofxfytc, bafn) = outputCnt.getValue
          val binarySeq = bigInt2Seq(payload.data.toBigInt, length = width.axiData, unsigned = true)
          for {
            px <- 0 until pPx
            pt <- 0 until pTs
            pc <- 0 until pCi
          } {
            val got = binarySeq((px * pTs + pt) * pCi + pc)
            val ref = outputFMap(bafn)(cofxfytc)(px)(pt)(pc)
            assert(got == ref, s"fMapOut mismatch at cofxfytc=$cofxfytc bafn=$bafn " +
              s"px=$px pt=$pt pc=$pc: ref=$ref got=$got")
          }
          assert(payload.keep.toBigInt == (BigInt(1) << payload.keep.getWidth) - 1)
          assert(payload.last.toBoolean == ((cofxfytc + 1) % (tWr * pWr / pCi / pPx) == 0),
            s"fMapOut last mismatch at cofxfytc=$cofxfytc bafn=$bafn")
          outputCnt.increment()
        }

        dut.clockDomain.waitActiveEdgeWhere {
          val done = outputCnt.getOvfl && resOutTCoIdx == resOutFMap.length
          if (!outputCnt.getOvfl) {
            printProgress(outputCnt.getValue.last, outputCnt.thresholdList.length, "[Output FMap]")
          }
          if (done) {
            val time = simTime()
            val cycles = time / 10
            val cyclesPerImage = cycles.toDouble / batch
            val fps = (freqMHz * 1e6) / cyclesPerImage
            val gopsPerImage = totalOpsPerSample / 1e9
            val gops = gopsPerImage * fps
            println(
              f"""
                 |==================================================
                 |Simulation PASSED: $designName
                 |  simTime          : $time
                 |  simCycles        : $cycles (batch = $batch)
                 |  cycles / image   : $cyclesPerImage%.1f
                 |  ops / image      : $gopsPerImage%.3f GOP
                 |  FPS @ ${freqMHz}%.0f MHz   : $fps%.2f FPS
                 |  GOP/s @ ${freqMHz}%.0f MHz : $gops%.2f GOP/s
                 |==================================================""".stripMargin)
          }
          done
        }
      }
  }
}
