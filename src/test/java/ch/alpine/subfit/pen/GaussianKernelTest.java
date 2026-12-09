package ch.alpine.subfit.pen;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.red.Total;

class GaussianKernelTest {
  @Test
  void test() {
    GaussianKernel gaussianKernel = new GaussianKernel(11, RealScalar.ONE);
    Tensor vec = gaussianKernel.at(6);
    Tolerance.CHOP.requireClose(Total.of(vec), RealScalar.of(1));
  }
}
