import AsyncStorage from '@react-native-async-storage/async-storage';

// AsyncStorage keys for the detection preferences shown in Settings.
export const SENSITIVITY_KEY = 'sensitivity';
export const MODEL_TYPE_KEY = 'model_type';

// Sensitivity labels shown in Settings, with the confidence threshold each
// one sends to the backend (a lower threshold means more sensitive).
export const SENSITIVITY_LEVELS = ['High', 'Medium', 'Low'];
export const SENSITIVITY_THRESHOLDS = {
  High: '0.25',
  Medium: '0.40',
  Low: '0.60',
};
export const DEFAULT_SENSITIVITY = 'Medium';

// Model names accepted by the backend /api/predict endpoint.
export const MODEL_TYPES = ['yolo', 'cnn', 'classic'];
export const DEFAULT_MODEL_TYPE = 'yolo';

export function thresholdForSensitivity(sensitivity) {
  return SENSITIVITY_THRESHOLDS[sensitivity] ?? SENSITIVITY_THRESHOLDS[DEFAULT_SENSITIVITY];
}

function isSensitivity(value) {
  return SENSITIVITY_LEVELS.includes(value);
}

function isModelType(value) {
  return MODEL_TYPES.includes(value);
}

export async function loadSensitivity() {
  try {
    const stored = await AsyncStorage.getItem(SENSITIVITY_KEY);
    return isSensitivity(stored) ? stored : DEFAULT_SENSITIVITY;
  } catch (error) {
    console.warn('Could not load sensitivity preference:', error);
    return DEFAULT_SENSITIVITY;
  }
}

export async function saveSensitivity(sensitivity) {
  try {
    await AsyncStorage.setItem(SENSITIVITY_KEY, sensitivity);
  } catch (error) {
    console.warn('Could not save sensitivity preference:', error);
  }
}

export async function loadModelType() {
  try {
    const stored = await AsyncStorage.getItem(MODEL_TYPE_KEY);
    return isModelType(stored) ? stored : DEFAULT_MODEL_TYPE;
  } catch (error) {
    console.warn('Could not load model preference:', error);
    return DEFAULT_MODEL_TYPE;
  }
}

export async function saveModelType(modelType) {
  try {
    await AsyncStorage.setItem(MODEL_TYPE_KEY, modelType);
  } catch (error) {
    console.warn('Could not save model preference:', error);
  }
}
