/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package opennlp.dl;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the platform hint {@link AbstractDL#initializeNative} adds to ONNX Runtime native
 * loading errors. The test class path has the CPU ONNX Runtime artifact, which bundles a
 * native library for Linux on x86-64 and none for Solaris on SPARC.
 */
class AbstractDLNativeLibraryErrorTest {

  private static final String UNSUPPORTED_OS = "SunOS";
  private static final String UNSUPPORTED_ARCH = "sparcv9";
  private static final String SUPPORTED_OS = "Linux";
  private static final String SUPPORTED_ARCH = "amd64";

  @Test
  void returnsTheResultWhenTheCallSucceeds() {
    assertEquals("session", AbstractDL.initializeNative(() -> "session",
        UNSUPPORTED_OS, UNSUPPORTED_ARCH));
  }

  @Test
  void namesThePlatformWhenNoNativeLibraryIsBundled() {
    final UnsatisfiedLinkError original = new UnsatisfiedLinkError("no onnxruntime");

    final UnsatisfiedLinkError wrapped = assertThrows(UnsatisfiedLinkError.class,
        () -> AbstractDL.initializeNative(() -> {
          throw original;
        }, UNSUPPORTED_OS, UNSUPPORTED_ARCH));

    assertTrue(wrapped.getMessage().contains(UNSUPPORTED_OS + "/" + UNSUPPORTED_ARCH));
    assertSame(original, wrapped.getCause());
  }

  @Test
  void keepsTheOriginalErrorWhenANativeLibraryIsBundled() {
    final UnsatisfiedLinkError original = new UnsatisfiedLinkError("libgomp.so.1 missing");

    assertSame(original, assertThrows(UnsatisfiedLinkError.class,
        () -> AbstractDL.initializeNative(() -> {
          throw original;
        }, SUPPORTED_OS, SUPPORTED_ARCH)));
  }

  @Test
  void namesThePlatformAfterAFailedClassInitialization() {
    final NoClassDefFoundError original = failedClassInitialization();

    final NoClassDefFoundError wrapped = assertThrows(NoClassDefFoundError.class,
        () -> AbstractDL.initializeNative(() -> {
          throw original;
        }, UNSUPPORTED_OS, UNSUPPORTED_ARCH));

    assertTrue(wrapped.getMessage().contains(UNSUPPORTED_OS + "/" + UNSUPPORTED_ARCH));
    assertSame(original, wrapped.getCause());
  }

  @Test
  void keepsAFailedClassInitializationWhenANativeLibraryIsBundled() {
    final NoClassDefFoundError original = failedClassInitialization();

    assertSame(original, assertThrows(NoClassDefFoundError.class,
        () -> AbstractDL.initializeNative(() -> {
          throw original;
        }, SUPPORTED_OS, SUPPORTED_ARCH)));
  }

  @Test
  void keepsAMissingClassThatIsNotAFailedInitialization() {
    final NoClassDefFoundError original = new NoClassDefFoundError("other/Dependency");

    assertSame(original, assertThrows(NoClassDefFoundError.class,
        () -> AbstractDL.initializeNative(() -> {
          throw original;
        }, UNSUPPORTED_OS, UNSUPPORTED_ARCH)));
  }

  /**
   * Builds the error the JVM throws on a second use of a class whose static initializer failed:
   * a {@link NoClassDefFoundError} caused by an {@link ExceptionInInitializerError}.
   */
  private static NoClassDefFoundError failedClassInitialization() {
    final NoClassDefFoundError error =
        new NoClassDefFoundError("Could not initialize class ai.onnxruntime.OrtEnvironment");
    error.initCause(new ExceptionInInitializerError("java.lang.UnsatisfiedLinkError: no onnxruntime"));
    return error;
  }
}
