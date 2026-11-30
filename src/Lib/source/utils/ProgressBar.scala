import scala.concurrent.{ExecutionContext, Future, Await}
import scala.concurrent.duration._
import java.util.concurrent.atomic.AtomicInteger
import scala.util.{Either, Left, Right}

object ProgressBar {
  case class ProgressConfig(
                             barLength: Int = 50,
                             minIntervalMs: Long = 100, // Minimum refresh interval (ms)
                             flush: Boolean = true,
                             showTime: Boolean = true
                           )

  @volatile private var initialStartTime: Long = 0
  @volatile private var lastUpdateTime: Long = 0
  @volatile private var lastIdx: Long = 0

  def reset(): Unit = {
    initialStartTime = 0
    lastUpdateTime = 0
  }

  def printProgress(idx: Int, length: Int, info: String = "[Progress]"): Unit = {
    printProgress(idx, length, info, ProgressConfig())
  }

  def printProgress(
                     idx: Int,
                     length: Int,
                     info: String,
                     config: ProgressConfig
                   ): Unit = {
    // Initialize start timestamp on first update
    if (initialStartTime == 0) {
      initialStartTime = System.currentTimeMillis()
      lastUpdateTime = initialStartTime
      lastIdx = 0
    }

    def validateParams(): Either[String, Unit] = {
      for {
        _ <- Either.cond(length > 0, (), "Length must be positive")
        _ <- Either.cond(config.barLength > 0, (), "Bar length must be positive")
        _ <- Either.cond(config.minIntervalMs >= 0, (), "Minimum interval must be non-negative")
        _ <- Either.cond(idx >= 0 && idx < length, (), s"Index must be between 0 and $length")
      } yield ()
    }

    def formatDuration(duration: Long): String = {
      val seconds = duration / 1000
      val minutes = seconds / 60
      val hours = minutes / 60
      f"${hours}%02d:${minutes % 60}%02d:${seconds % 60}%02d"
    }

    def calculateRate(count: Int, elapsedTime: Long): Double = {
      if (elapsedTime <= 0) 0.0
      else count.toDouble / (elapsedTime / 1000.0)
    }

    def buildProgressBar(progress: Double): String = {
      val filledLength = (progress * config.barLength / 100).toInt
      val emptyLength = config.barLength - filledLength
      "#" * filledLength + "-" * emptyLength
    }

    def buildTimeInfo(progress: Double, elapsedTime: Long): String = {
      if (!config.showTime) ""
      else {
        val rate = calculateRate(idx + 1, elapsedTime)
        val eta = if (progress > 0 && rate > 0) {
          val remainingItems = length - (idx + 1)
          val remainingTimeSeconds = remainingItems / rate
          s" | ETA: ${formatDuration(remainingTimeSeconds.toLong * 1000)}"
        } else " | ETA: --:--:--"

        s" | Time: ${formatDuration(elapsedTime)}$eta | Rate: ${f"$rate%.2f"}/s"
      }
    }

    def shouldUpdate(): Boolean = {
      val currentTime = System.currentTimeMillis()
      val timeSinceLastUpdate = currentTime - lastUpdateTime

      // Refresh progress bar when:
      // 1. First element
      // 2. Final element
      // 3. Elapsed time since last refresh exceeds minIntervalMs
      (idx == 0 || idx == length - 1 || timeSinceLastUpdate >= config.minIntervalMs) && idx != lastIdx
    }

    validateParams() match {
      case Left(error) =>
        throw new IllegalArgumentException(error)
      case Right(_) if shouldUpdate() =>
        val progress = ((idx + 1) * 100.0) / length
        val currentTime = System.currentTimeMillis()
        val elapsedTime = currentTime - initialStartTime
        val progressBar = buildProgressBar(progress)
        val timeInfo = buildTimeInfo(progress, elapsedTime)

        val output = f"$info [$progressBar] $progress%.1f%%$timeInfo"

        if (config.flush) {
          print(s"\r${" " * 100}\r$output")
        } else {
          print(output)
        }

        if (idx + 1 == length) println()

        // Update last refresh timestamp
        lastUpdateTime = currentTime
        lastIdx = idx

      case _ => // Skip refresh
    }
  }

  def processParallel[T, R](
                             items: Seq[T],
                             processFn: T => R,
                             info: String = "[Processing]",
                             config: ProgressConfig = ProgressConfig()
                           )(implicit ec: ExecutionContext): Future[Seq[R]] = {
    reset()

    val totalSize = items.size
    val counter = new AtomicInteger(0)

    val futures = items.map { item =>
      Future {
        val result = processFn(item)
        val current = counter.incrementAndGet()
        printProgress(current - 1, totalSize, info, config)
        result
      }
    }

    Future.sequence(futures)
  }
}

