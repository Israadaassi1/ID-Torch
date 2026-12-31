/** Which dataset modality a given model task trains against. The executor
 * routes on Dataset.modality (studio_api.training.executor.execute_training),
 * so the Train page's launch form must only offer compatible datasets. */
export type TrainableModality = "image" | "text" | "tabular" | "audio";

export function modalityForTask(task: string | undefined): TrainableModality {
  if (task === "image_classification" || task === "segmentation" || task === "object_detection") {
    return "image";
  }
  if (task === "audio_classification") return "audio";
  if (task === "text_classification") return "text";
  // seq2seq included: its data is a CSV of source and target texts.
  return "tabular";
}
