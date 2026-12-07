// code by jph
package ch.alpine.subfit.dict;

import java.nio.file.Path;

import ch.alpine.tensor.ext.HomeDirectory;

enum StaticHelper {
  ;
  public static final Path ROOT = HomeDirectory.Database.resolve("freedict");
}
