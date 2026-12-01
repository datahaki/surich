// code by jph
package ch.alpine.surich.net.img;

import java.io.IOException;
import java.nio.file.Path;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.ext.HomeDirectory;
import ch.alpine.tensor.io.Import;

enum GrayscaleImage {
  wa,
  ma,
  ec,
  sr,
  zu;

  public static final Scalar xFF = RealScalar.of(255.0);

  public Tensor load_unitize() {
    return Import.of("ch/alpine/surich/net/img/gray_" + name() + ".png").divide(xFF);
  }

  static void main() throws IOException {
    Path path = HomeDirectory.Pictures.resolve("gray_sr.png");
    Tensor image = Import.of(path);
    IO.println(Dimensions.of(image));
  }
}
