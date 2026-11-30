object MathUtils {
  /** Euclidean (always non-negative) modulo: result in [0, m). */
  def mod(n: Int, m: Int): Int = (n % m + m) % m
}
