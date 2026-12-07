/**
 * Low-latency AudioWorkletProcessor for Fuyu live microphone streaming.
 * Collects mono Float32 samples into 1024-sample chunks and transfers them
 * off the audio thread without blocking or echoing to speakers.
 */
class FuyuMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunkSize = 1024;
    this._buf = new Float32Array(this._chunkSize);
    this._offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel) return true;

    let read = 0;
    while (read < channel.length) {
      const space = this._chunkSize - this._offset;
      const copyCount = Math.min(space, channel.length - read);
      this._buf.set(channel.subarray(read, read + copyCount), this._offset);
      this._offset += copyCount;
      read += copyCount;

      if (this._offset >= this._chunkSize) {
        const out = this._buf;
        this.port.postMessage(out, [out.buffer]);
        this._buf = new Float32Array(this._chunkSize);
        this._offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("fuyu-mic-processor", FuyuMicProcessor);
