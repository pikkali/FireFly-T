/**
 * End-to-end Verilator verification for Spikingformer-4-256 on CIFAR-10 (G = 4, 304 DSPs).
 *
 * Pass `--param-dir src/FireFly-T/param/QuantBinarySpikingformerCifar10` to simulate
 * with exported quantized weights instead of synthetic random weights.
 */
object SimFireFlyT_Cifar10_Spikingformer_4_256 {

  def main(args: Array[String]): Unit = {
    val designName = "FireFlyT_Cifar10_Spikingformer_4_256"
    val opts = FireFlyTSimRunner.parseArgs(
      args,
      defaultBatch = 1,
      defaultParamArchive = Some("data/params/spikingformer_4_256_cifar10.tar.gz"),
      defaultFireRate = 0.1
    )
    val width = FireFlyTSimRunner.defaultWidth
    val config = FireFlyTSimRunner.defaultConfig(mux = 2, worker = 2)
    val depth = FireFlyTSimRunner.defaultDepth(config)

    val spsSpecs = Seq(
      (32, 32, 32, 32,  32,  64, 0),
      (32, 32, 16, 16,  64, 128, 1),
      (16, 16,  8,  8, 128, 256, 1),
      ( 8,  8,  8,  8, 256, 256, 0)
    )

    val resolvedParamDir = FireFlyTSimRunner.resolveParamDir(designName, opts)
    val (layer, scale) = FireFlyTSimRunner.buildSpikingformer(
      spsSpecs = spsSpecs, attnSize = 8, embedDim = 256, numBlocks = 4,
      width = width, config = config, batch = opts.batch, seed = opts.seed,
      inputFireRate = opts.inputFireRate, paramDir = resolvedParamDir
    )

    FireFlyTSimRunner.run(
      designName = designName,
      width = width, depth = depth, config = config,
      layer = layer, scale = scale,
      batch = opts.batch, seed = opts.seed, freqMHz = opts.freqMHz,
      emitVerilog = opts.emitVerilog
    )
  }
}
