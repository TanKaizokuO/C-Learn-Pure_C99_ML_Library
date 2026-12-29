/*
 * test_regression.c — Linear and logistic regression against hand-computed
 * answers. Weights are set by hand so no result depends on the RNG.
 */

#include <stdio.h>

#include "linear_regression.h"
#include "logistic_regression.h"
#include "test_utils.h"
#include "tests.h"

#define EPS 1e-5f

static void test_linear_one_step(void) {
  float x[] = {1.0f, 2.0f, 3.0f};
  float t[] = {2.0f, 5.0f, 9.0f};
  Matrix X = {3, 1, x};
  Matrix y = {3, 1, t};

  LinearRegression model = create_linear_regression(1);
  model.weights.data[0] = 2.0f;
  model.bias = 1.0f;

  /* y_pred = 2x + 1 = {3, 5, 7}, error = {1, 0, -2} */
  Matrix pred = predict(&model, X);
  ASSERT_FLOAT_NEAR(pred.data[0], 3.0f, EPS);
  ASSERT_FLOAT_NEAR(pred.data[1], 5.0f, EPS);
  ASSERT_FLOAT_NEAR(pred.data[2], 7.0f, EPS);
  free_matrix(&pred);

  /* dW = 2/3 * -5 = -10/3, db = 2/3 * -1 = -2/3 */
  train_linear_regression(&model, X, y, 1, 0.1f);
  ASSERT_FLOAT_NEAR(model.weights.data[0], 2.0f + 1.0f / 3.0f, EPS);
  ASSERT_FLOAT_NEAR(model.bias, 1.0f + 1.0f / 15.0f, EPS);

  free_linear_regression(&model);
}

static void test_linear_recovers_line(void) {
  float x[] = {-1.0f, 0.0f, 1.0f, 2.0f};
  float t[] = {-1.0f, 2.0f, 5.0f, 8.0f}; /* y = 3x + 2 */
  Matrix X = {4, 1, x};
  Matrix y = {4, 1, t};

  LinearRegression model = create_linear_regression(1);
  train_linear_regression(&model, X, y, 1000, 0.1f);
  ASSERT_FLOAT_NEAR(model.weights.data[0], 3.0f, 1e-3f);
  ASSERT_FLOAT_NEAR(model.bias, 2.0f, 1e-3f);

  free_linear_regression(&model);
}

static void test_logistic_one_step(void) {
  float x[] = {-1.0f, 1.0f};
  float t[] = {0.0f, 1.0f};
  Matrix X = {2, 1, x};
  Matrix y = {2, 1, t};

  LogisticRegression model = create_logistic_regression(1);
  model.weights.data[0] = 0.0f;
  model.bias = 0.0f;

  /* sigmoid(0) = 0.5, error = {0.5, -0.5}, dW = -0.5, db = 0 */
  train_logistic_regression(&model, X, y, 1, 1.0f);
  ASSERT_FLOAT_NEAR(model.weights.data[0], 0.5f, EPS);
  ASSERT_FLOAT_NEAR(model.bias, 0.0f, EPS);

  /* sigmoid(-0.5) = 0.377541, sigmoid(0.5) = 0.622459 */
  Matrix pred = predict_logistic(&model, X);
  ASSERT_FLOAT_NEAR(pred.data[0], 0.377541f, EPS);
  ASSERT_FLOAT_NEAR(pred.data[1], 0.622459f, EPS);
  free_matrix(&pred);

  free_logistic_regression(&model);
}

void run_regression_tests(void) {
  printf("-- Regression tests --\n");
  test_linear_one_step();
  test_linear_recovers_line();
  test_logistic_one_step();
}
