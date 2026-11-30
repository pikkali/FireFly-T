/**
 * Single/Multi Memory with Same/Different Write Address, No/With Linked Data
 */
import spinal.core._
import spinal.lib._

import scala.language.postfixOps


object AnyMemWriteSync {
  // Single Memory with Write
  def apply[T1 <: Data, T2 <: Data](mem: Mem[T1], wCmd: Stream[AddressValuePair[T2, T1]]): Unit = {
    wCmd.freeRun()
    mem.write(
      address = wCmd.address.asBits.asUInt.resized,
      data = wCmd.value,
      enable = wCmd.valid
    )
  }

  def apply[T1 <: Data, T2 <: Data](mem: Mem[T1], wCmd: Flow[AddressValuePair[T2, T1]]): Unit = {
    mem.write(
      address = wCmd.address.asBits.asUInt.resized,
      data = wCmd.value,
      enable = wCmd.valid
    )
  }

  // Multiple Memories with Write, Same Write Address, Same Write Data
  def sWAsWD[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Stream[AddressValuePair[T2, T1]]): Unit = {
    wCmd.freeRun()
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.address.asBits.asUInt.resized,
        data = wCmd.value,
        enable = wCmd.valid
      )
    }
  }

  def sWAsWD[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Flow[AddressValuePair[T2, T1]]): Unit = {
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.address.asBits.asUInt.resized,
        data = wCmd.value,
        enable = wCmd.valid
      )
    }
  }

  // Multiple Memories with Write, Same Write Address, Different Write Data
  def fork[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Stream[AddressValuePair[T2, Vec[T1]]]): Unit = {
    wCmd.freeRun()
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.address.asBits.asUInt.resized,
        data = wCmd.value(i),
        enable = wCmd.valid
      )
    }
  }

  def fork[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Flow[AddressValuePair[T2, Vec[T1]]]): Unit = {
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.address.asBits.asUInt.resized,
        data = wCmd.value(i),
        enable = wCmd.valid
      )
    }
  }

  // Multiple Memories with Write, Different Write Address, Same Write Data
  def dWAsWD[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Stream[AddressValuePair[Vec[T2], T1]]): Unit = {
    wCmd.freeRun()
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.address(i).asBits.asUInt.resized,
        data = wCmd.value,
        enable = wCmd.valid
      )
    }
  }

  def dWAsWD[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Flow[AddressValuePair[Vec[T2], T1]]): Unit = {
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.address(i).asBits.asUInt.resized,
        data = wCmd.value,
        enable = wCmd.valid
      )
    }
  }

  // Multiple Memories with Write, Different Write Address, Different Write Data
  def apply[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Stream[Vec[AddressValuePair[T2, T1]]]): Unit = {
    wCmd.freeRun()
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.payload(i).address.asBits.asUInt.resized,
        data = wCmd.payload(i).value,
        enable = wCmd.valid
      )
    }
  }

  def apply[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], wCmd: Flow[Vec[AddressValuePair[T2, T1]]]): Unit = {
    for (i <- mem.indices) {
      mem(i).write(
        address = wCmd.payload(i).address.asBits.asUInt.resized,
        data = wCmd.payload(i).value,
        enable = wCmd.valid
      )
    }
  }


}
