// code by jph
package ch.alpine.subfit;

import java.awt.Container;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import javax.swing.JLabel;
import javax.swing.SwingConstants;

import ch.alpine.bridge.pro.ManipulateProvider;
import ch.alpine.bridge.ref.ann.FieldInitCollapsed;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.Fuse;

@ReflectionMarker
public abstract class BaseNetDemo implements ManipulateProvider {
  private final ExecutorService executorService = Executors.newSingleThreadExecutor();
  // ---
  public transient Fuse retrain = Fuse.init();
  public Integer batch_size = 20;
  @FieldInitCollapsed
  public final OptParam optParam = new OptParam();
  private NetTrainComponent netTrainComponent;

  protected abstract NetTrainComponentSupplier supplier();

  @Override
  public Container getContainer() {
    if (retrain.getAndClear()) {
      if (Objects.isNull(netTrainComponent) || !netTrainComponent.isRunning()) {
        NetTrainComponentSupplier netTrainComponentSupplier = supplier();
        netTrainComponent = netTrainComponentSupplier.get();
        executorService.submit(() -> {
          try {
            netTrainComponent.runAsBatches(optParam, batch_size);
            netTrainComponent.cancel();
          } catch (Exception exception) {
            exception.printStackTrace();
          }
        });
      } else {
        netTrainComponent.cancel();
      }
    }
    return Objects.isNull(netTrainComponent) //
        ? new JLabel("press button to start", SwingConstants.CENTER)
        : netTrainComponent;
  }

  @Override
  public final void windowClosed() {
    if (Objects.nonNull(netTrainComponent))
      netTrainComponent.cancel();
    executorService.shutdown();
  }
}
