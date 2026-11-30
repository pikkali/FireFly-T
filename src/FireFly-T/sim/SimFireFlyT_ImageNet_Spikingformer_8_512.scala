/**
 * End-to-end Verilator verification for Spikingformer-8-512 on ImageNet (G = 4, 304 DSPs).
 */
object SimFireFlyT_ImageNet_Spikingformer_8_512 {

  def main(args: Array[String]): Unit = {
    val designName = "FireFlyT_ImageNet_Spikingformer_8_512"
    val opts = FireFlyTSimRunner.parseArgs(
      args,
      defaultBatch = 1,
      defaultParamArchive = Some("data/params/spikingformer_8_512_imagenet.tar.gz"),
      defaultFireRate = 0.1
    )
    val width = FireFlyTSimRunner.defaultWidth
    val config = FireFlyTSimRunner.defaultConfig(mux = 2, worker = 2)
    val depth = FireFlyTSimRunner.defaultDepth(config)

    val spsSpecs = Seq(
      (112, 112, 56, 56,  64, 128, 1),
      ( 56,  56, 28, 28, 128, 256, 1),
      ( 28,  28, 14, 14, 256, 512, 1),
      ( 14,  14, 14, 14, 512, 512, 0)
    )

    val resolvedParamDir = FireFlyTSimRunner.resolveParamDir(designName, opts)
    val (layer, scale) = FireFlyTSimRunner.buildSpikingformer(
      spsSpecs = spsSpecs, attnSize = 14, embedDim = 512, numBlocks = 8,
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
