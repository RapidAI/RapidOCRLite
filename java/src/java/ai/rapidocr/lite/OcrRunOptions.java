package ai.rapidocr.lite;

/**
 * Created by Thomas on 02/12/2026.
 */
public final class OcrRunOptions {

    private final boolean useDet;
    private final boolean useCls;
    private final boolean useRec;

    public OcrRunOptions(OcrRunOptions.Builder builder) {
        if (!builder.useDet && !builder.useCls && !builder.useRec) {
            throw new IllegalArgumentException(
                    "At least one OCR task must be enabled"
            );
        }
        this.useDet = builder.useDet;
        this.useCls = builder.useCls;
        this.useRec = builder.useRec;
    }

    public static OcrRunOptions.Builder builder() {
        return new OcrRunOptions.Builder();
    }

    public boolean isUseDet() {
        return useDet;
    }

    public boolean isUseCls() {
        return useCls;
    }

    public boolean isUseRec() {
        return useRec;
    }

    public static final class Builder {
        private boolean useDet = true;
        private boolean useCls = true;
        private boolean useRec = true;

        private Builder() {
        }

        public OcrRunOptions.Builder useDet(boolean v) {
            this.useDet = v;
            return this;
        }
        public OcrRunOptions.Builder useCls(boolean v) {
            this.useCls = v;
            return this;
        }
        public OcrRunOptions.Builder useRec(boolean v) {
            this.useRec = v;
            return this;
        }

        public OcrRunOptions build() {
            return new OcrRunOptions(this);
        }
    }
}
