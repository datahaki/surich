// code by jph
package ch.alpine.subfit.mus;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.ext.HomeDirectory;
import ch.alpine.tensor.io.Import;

enum OneHotLHData {
  INSTANCE;

  private final Tensor pieces = Tensors.empty();

  OneHotLHData() {
    Path PATH = HomeDirectory.Database.resolve("Sequences", "OneHotLH");
    try {
      List<Path> list = Files.list(PATH).toList();
      for (Path file : list)
        pieces.append(Import.of(file));
    } catch (Exception e) {
      System.err.println();
    }
  }

  public Tensor pieces() {
    return pieces.unmodifiable();
  }
}
