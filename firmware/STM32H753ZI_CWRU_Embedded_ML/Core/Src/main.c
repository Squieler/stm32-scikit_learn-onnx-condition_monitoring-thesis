/* USER CODE BEGIN Header */
/**
 ******************************************************************************
 * @file           : main.c
 * @brief          : Main program body
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2026 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "app_x-cube-ai.h"
#include "usb_device.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

#include <string.h> // Used for memcpy().
#include <stdio.h> // Used for creating message buffers.
#include <math.h> // Used for mathematical calculations.
#include "usbd_cdc_if.h" // Used for USB transmissions.
#include "ringbuffer.h" // Used for sliding window.

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

// The window size definition,
#define WINDOW_SIZE 2048

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */

volatile uint8_t windowReady = 0; // Flag for the array is ready for feature extraction.

// Variables for USB receive,
/* Private variables ---------------------------------------------------------*/
extern uint8_t rxBuffer[WINDOW_SIZE * sizeof(float)]; // Buffer to hold incoming data
extern uint16_t rxLength; // Length of the received data
extern uint8_t dataFlag; // Flag to notify main.c

// Variable for the feature set,
extern float featureSet[AI_NETWORK_IN_1_SIZE]; // Peak to peak, Kurtosis, and Skewness.

// Sliding window for raw data,
float sliding_window[WINDOW_SIZE];
char rawDataBuffer[WINDOW_SIZE * sizeof(float)];
ring_buffer_t rawDataRingBuffer;

uint32_t incomingByteCounter;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
static void MX_GPIO_Init(void);
/* USER CODE BEGIN PFP */

// Used to calculate the optimised feature set for Gradient Boosting model,
void extract_features(const float *windowPtr, float *out_features);

// Used to send calculated features to PC,
void sendFeatures();

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MPU Configuration--------------------------------------------------------*/
  MPU_Config();

  /* Enable the CPU Cache */

  /* Enable I-Cache---------------------------------------------------------*/
  SCB_EnableICache();

  /* Enable D-Cache---------------------------------------------------------*/
  SCB_EnableDCache();

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USB_DEVICE_Init();
  MX_X_CUBE_AI_Init();
  /* USER CODE BEGIN 2 */

	// Init. ring buffer,
	ring_buffer_init(&rawDataRingBuffer, rawDataBuffer, sizeof(rawDataBuffer));

  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
	while (1) {

		// Push the incoming data to the ring buffer,

		if (dataFlag == 1) {

			// Check for 2-byte RESET/SYNC command (0xFE 0xFE),
			if (rxLength == 2 && rxBuffer[0] == 0xFE && rxBuffer[1] == 0xFE) {

				// Reset window-fill state variables,
				windowReady = 0;

				// Reset the incoming byte counter to 0,
				incomingByteCounter = 0;

				// Respond with a 2-byte operation complete response (0xFD 0xFD),
				uint8_t ack_response[2] = { 0xFD, 0xFD };
				CDC_Transmit_FS(ack_response, 2);

				// Clear the flag so the USB interrupt can accept new data,
				dataFlag = 0;

			} else {

				// Only queue if we received at least a full float chunk,
				if (rxLength == 64) {

					// Push the incoming array to the ring buffer,
					ring_buffer_queue_arr(&rawDataRingBuffer, (char*) rxBuffer,
							rxLength);

					// Update the incoming byte counter,
					incomingByteCounter += rxLength;

					// Check if window is complete,
					if (incomingByteCounter == (WINDOW_SIZE * sizeof(float))) {
						// Set the flag to zero,
						windowReady = 1;
					}

				}

				// Clear the flag so the USB interrupt can accept new data,
				dataFlag = 0;

			}
		}

		// If the window is not ready, wait until before following operations,
		if (windowReady == 0)
			continue;

		// Toggle the user led 1 on the board,
		HAL_GPIO_TogglePin(TEST_LED1_GPIO_Port, TEST_LED1_Pin);

		// Set the flag to zero,
		windowReady = 0;

		// Set the incoming byte counter to zero,
		incomingByteCounter = 0;

		// Copy the raw data into float array,
		memcpy(sliding_window, rawDataBuffer, (WINDOW_SIZE * sizeof(float)));

		// Extract the optimised features,
		extract_features(sliding_window, featureSet);

		// Send features to PC,
//		sendFeatures();

    /* USER CODE END WHILE */

		MX_X_CUBE_AI_Process();
    /* USER CODE BEGIN 3 */
	}
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};
  RCC_CRSInitTypeDef RCC_CRSInitStruct = {0};

  /** Supply configuration update enable
  */
  HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY);

  /** Configure the main internal regulator output voltage
  */
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);

  while(!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI48|RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_DIV1;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.HSI48State = RCC_HSI48_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 4;
  RCC_OscInitStruct.PLL.PLLN = 60;
  RCC_OscInitStruct.PLL.PLLP = 2;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  RCC_OscInitStruct.PLL.PLLR = 2;
  RCC_OscInitStruct.PLL.PLLRGE = RCC_PLL1VCIRANGE_3;
  RCC_OscInitStruct.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;
  RCC_OscInitStruct.PLL.PLLFRACN = 0;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2
                              |RCC_CLOCKTYPE_D3PCLK1|RCC_CLOCKTYPE_D1PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV2;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV2;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_4) != HAL_OK)
  {
    Error_Handler();
  }

  /** Enable the SYSCFG APB clock
  */
  __HAL_RCC_CRS_CLK_ENABLE();

  /** Configures CRS
  */
  RCC_CRSInitStruct.Prescaler = RCC_CRS_SYNC_DIV1;
  RCC_CRSInitStruct.Source = RCC_CRS_SYNC_SOURCE_USB2;
  RCC_CRSInitStruct.Polarity = RCC_CRS_SYNC_POLARITY_RISING;
  RCC_CRSInitStruct.ReloadValue = __HAL_RCC_CRS_RELOADVALUE_CALCULATE(48000000,1000);
  RCC_CRSInitStruct.ErrorLimitValue = 34;
  RCC_CRSInitStruct.HSI48CalibrationValue = 32;

  HAL_RCCEx_CRSConfig(&RCC_CRSInitStruct);
}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOE_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(TEST_LED1_GPIO_Port, TEST_LED1_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(TEST_LED2_GPIO_Port, TEST_LED2_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin : TEST_LED1_Pin */
  GPIO_InitStruct.Pin = TEST_LED1_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(TEST_LED1_GPIO_Port, &GPIO_InitStruct);

  /*Configure GPIO pin : TEST_LED2_Pin */
  GPIO_InitStruct.Pin = TEST_LED2_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(TEST_LED2_GPIO_Port, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */

// Used to calculate the optimized feature set for Gradient Boosting model,
void extract_features(const float *windowPtr, float *out_features) {

	// The window size,
	uint32_t n = WINDOW_SIZE;

	// Define the max required variables,
	float max_val = windowPtr[0]; // Max.
	float min_val = windowPtr[0]; // Min.
	float sum = 0.0f; // Sum.
	float sum_abs_max = 0.0f; // Absolute max.

	for (int i = 0; i < n; i++) {
		float v = windowPtr[i]; // Take current value.
		if (v > max_val) // Check if bigger then current max value.
			max_val = v; // Bigger, store.
		if (v < min_val) // Check if smaller then current min value.
			min_val = v;  // Smaller, store.
		sum += v; // Add to create the sum.
		float abs_v = fabsf(v); // Find the absolute value of the current value.
		if (abs_v > sum_abs_max) // Check if the new peak is found or not.
			sum_abs_max = abs_v;  // Found, store.
	}

	float mean_val = sum / n; // Calculate mean.
	float pp = max_val - min_val; // Calculate peak to peak.

	// Calculate variance and std. deviation,
	float var_sum = 0.0f;
	for (int i = 0; i < n; i++) {
		float diff = windowPtr[i] - mean_val;
		var_sum += diff * diff;
	}
	float variance = var_sum / n;
	float std_val = sqrtf(variance);

	// Calculate kurtosis and skewness,
	float kurt_sum = 0.0f;
	float skew_sum = 0.0f;
	for (int i = 0; i < n; i++) {
		float diff = windowPtr[i] - mean_val;
		kurt_sum += diff * diff * diff * diff;
		skew_sum += diff * diff * diff;
	}
	float kurtosis = kurt_sum / (n * powf(std_val, 4));
	float skewness = skew_sum / (n * powf(std_val, 3));

	// Store in the same order as the Python feature list,
	out_features[0] = pp;
	out_features[1] = kurtosis;
	out_features[2] = skewness;

}

// Sends calculated features to PC,
void sendFeatures() {

	char msgBuffer[8192];
	sprintf(msgBuffer, "PP: %.10f, Kurtosis: %.10f, Skewness: %.10f\r\n",
			featureSet[0], featureSet[1], featureSet[2]);
	CDC_Transmit_FS((uint8_t*) msgBuffer, strlen(msgBuffer));

}

/* USER CODE END 4 */

 /* MPU Configuration */

void MPU_Config(void)
{
  MPU_Region_InitTypeDef MPU_InitStruct = {0};

  /* Disables the MPU */
  HAL_MPU_Disable();

  /** Initializes and configures the Region and the memory to be protected
  */
  MPU_InitStruct.Enable = MPU_REGION_ENABLE;
  MPU_InitStruct.Number = MPU_REGION_NUMBER0;
  MPU_InitStruct.BaseAddress = 0x0;
  MPU_InitStruct.Size = MPU_REGION_SIZE_4GB;
  MPU_InitStruct.SubRegionDisable = 0x87;
  MPU_InitStruct.TypeExtField = MPU_TEX_LEVEL0;
  MPU_InitStruct.AccessPermission = MPU_REGION_NO_ACCESS;
  MPU_InitStruct.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  MPU_InitStruct.IsShareable = MPU_ACCESS_SHAREABLE;
  MPU_InitStruct.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
  MPU_InitStruct.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

  HAL_MPU_ConfigRegion(&MPU_InitStruct);
  /* Enables the MPU */
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);

}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
	/* User can add his own implementation to report the HAL error return state */
	__disable_irq();
	while (1) {
	}
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
