package com.example.schoolio.controllers;

import java.util.List;
import java.util.function.Function;

import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.ai.openai.OpenAiChatOptions;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.temporal.TemporalAdjusters;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.Set;
import java.util.stream.Stream;

/**
 * REST Controller to expose a chat endpoint.
 */
@RestController
class ChatController {

    record RawTask(String name, String date, String dateType, int priority, String notes,
               Integer count, List<String> skipWeeks) {}
    record Task(String name, String dueDate, String dateConfidence, int priority, String notes) {}

    private Task resolve(RawTask t, DayOfWeek day) {
        if (t.date() == null || "unknown".equals(t.dateType()) || (day == null && "week".equals(t.dateType()))) {
            return new Task(t.name(), null, "unknown", t.priority(), t.notes());
        }
        LocalDate date = LocalDate.parse(t.date());
        boolean byWeek = "week".equals(t.dateType());
        if (byWeek) {
            date = date.with(TemporalAdjusters.previousOrSame(DayOfWeek.MONDAY))
                    .with(TemporalAdjusters.nextOrSame(day));
        }
        return new Task(t.name(), date.toString(),
                byWeek ? "section-dependent" : "explicit", t.priority(), t.notes());
    }

    private Stream<Task> expand(RawTask t, DayOfWeek day) {
        if (!"weekly".equals(t.dateType())) {
            return Stream.of(resolve(t, day));
        }
        if (day == null || t.date() == null || t.count() == null) {
            return Stream.of(new Task(t.name(), null, "unknown", t.priority(), t.notes()));
        }

        Set<LocalDate> skip = new HashSet<>();
        if (t.skipWeeks() != null) {
            t.skipWeeks().forEach(s -> skip.add(
                    LocalDate.parse(s).with(TemporalAdjusters.previousOrSame(DayOfWeek.MONDAY))));
        }

        List<Task> result = new ArrayList<>();
        LocalDate week = LocalDate.parse(t.date())
                .with(TemporalAdjusters.previousOrSame(DayOfWeek.MONDAY));
        while (result.size() < t.count()) {
            if (!skip.contains(week)) {
                LocalDate due = week.with(TemporalAdjusters.nextOrSame(day));
                result.add(new Task(t.name() + " " + (result.size() + 1), due.toString(),
                        "section-dependent", t.priority(), t.notes()));
            }
            week = week.plusWeeks(1);
        }
        return result.stream();
    }

    private final ChatClient chatClient;

    /**
     * We inject the ChatClient here. It is configured by Spring Boot to work with
     * the AI provider defined in application.properties (e.g., OpenAI, Google, etc.).
     */
    public ChatController(ChatClient.Builder chatClientBuilder, List<Function<?, ?>> toolFunctions) {
        // Here we build the ChatClient and register the tool functions.
        // This makes the "getCurrentWeather" function available to the LLM.
        this.chatClient = chatClientBuilder.build();
    }
    
    @GetMapping("/chat")
    public String chat(@RequestParam String message) {
        // The Prompt object encapsulates the user's message and the functions
        // available for tool calling.
        Prompt prompt = new Prompt(new UserMessage(message));
        
        // Send the prompt to the chat client. Spring AI and the LLM will
        // determine if a function call is needed.
        ChatResponse response = chatClient.prompt(prompt).call().chatResponse();
        
        // Return the generated content from the response.
        return response.getResult().getOutput().getText();
    }

    @PostMapping(value = "/chat/sections", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<String> detectSections(
            @RequestParam("syllabus") MultipartFile file) {

        if (file.isEmpty()) {
            return ResponseEntity.badRequest().body("No file uploaded");
        }

        try (PDDocument document = PDDocument.load(file.getInputStream())) {

            PDFTextStripper textStripper = new PDFTextStripper();
            textStripper.setSortByPosition(true);

            String content = textStripper.getText(document);
            content = content.replaceAll("\\.{5,}", " ");
            System.out.println("SYLLABUS TEXT LENGTH: " + content.length());

            String promptText = """
                You are analyzing a university course syllabus.

                Identify the distinct course sections that a student
                may need to choose from when using a student planner.

                Sections may include lab sections, discussion sections,
                recitation sections, lecture sections, or other scheduled
                course sections.

                Return ONLY valid JSON using this structure:

                {
                    "hasSections": true,
                    "sections": [
                        {
                            "name": "Section 1",
                            "meetingTime": null,
                            "details": "Lab section"
                        }
                    ]
                }

                If no sections are identified, return:

                {
                    "hasSections": false,
                    "sections": []
                }

                RULES:
                - Identify sections using information provided in the syllabus.
                - Include each distinct section a student could be enrolled in.
                - Extract section names, identifiers, meeting days, and times
                when available.
                - Connect section identifiers with their corresponding
                meeting schedules when the syllabus makes that relationship clear.
                - Do not mistake different course activities or weekly topics
                for separate sections.
                - Do not invent section names, meeting times, or schedules.
                - If a section's meeting time is not specified, use null.
                - If the syllabus does not identify distinct sections,
                return hasSections as false and an empty sections array.
                - Do not include explanations outside the JSON.

                SECTION IDENTIFICATION RULES:
                - Each distinct enrollment option must be represented by exactly one section object, even if that option meets on multiple days.
                - A weekday is not automatically a separate section.
                - Different section identifiers should remain separate, even if they share the same meeting time.
                - Do not create separate sections for individual weekdays if they belong to the same enrollment option.
                - Preserve the relationship between section identifiers and their corresponding meeting schedules.
                - If multiple weekdays belong to one section, include all of them in that section's meetingTime.
                - Use consistent weekday names and time formatting.
                - Format meeting days using full weekday names (Monday, Tuesday, etc.).
                - Format meeting times as "Monday, 1:30 PM - 4:30 PM".
                - For multiple meeting days, separate days with commas.
                - Use a 12-hour clock with AM/PM.
                - Do not combine schedules from different sections.
                - Do not infer that a weekday belongs to a section unless the syllabus establishes that relationship.

                SYLLABUS:
                """ + content;

            OpenAiChatOptions options = OpenAiChatOptions.builder()
                .model("openai/gpt-oss-20b")
                .maxTokens(1200)
                .reasoningEffort("low")
                .build();

            Prompt prompt = new Prompt(
                List.of(new UserMessage(promptText)),
                options
            );

            ChatResponse response = chatClient.prompt(prompt)
                .call()
                .chatResponse();

            String result = response.getResult()
                .getOutput()
                .getText();

            System.out.println("DETECTED SECTIONS:");
            System.out.println(result);

            return ResponseEntity.ok(result);

        } catch (Exception e) {
            e.printStackTrace();
            return ResponseEntity.status(500)
                .body("Error detecting course sections");
        }
    }

    @PostMapping(value = "/chat/upload", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<String> uploadSyllabus(@RequestParam("syllabus") MultipartFile file, @RequestParam("section") String section, @RequestParam("meetingDay") String meetingDay) {
        if (file.isEmpty()) {
            return ResponseEntity.badRequest().body("No file uploaded");
        }

        try (PDDocument document = PDDocument.load(file.getInputStream())) {
        PDFTextStripper textStripper = new PDFTextStripper();
        textStripper.setSortByPosition(true);

        String content = textStripper.getText(document);
        content = content.replaceAll("\\.{5,}", " ");

        System.out.println("PDF TEXT LENGTH: " + content.length());
        System.out.println("PDF TEXT PREVIEW: " + content.substring(Math.max(0, content.length() - 10000)));

        
        
        String promptText = """
            You are a student planner assistant.

            Extract actionable academic tasks from the provided course syllabus.
            Include assignments, exams, quizzes, projects, presentations, lab work, and other work the student is expected to complete.

            Return ONLY a valid JSON array. Do not include Markdown, code fences, explanations, or additional text.

            Each task must use this exact structure:
            [
            {
                "name": "Research Paper",
                "date": "2026-10-12",
                "dateType": "week",
                "priority": 3,
                "notes": "Submit through the course website."
            }
            ]

            DATE RULES:
            - Do NOT calculate weekdays or section meeting dates.
            - dateType "week": the deadline depends on when the section meets. Set date to the FIRST day of the relevant week, copied from the schedule.
            - dateType "exact": the syllabus states a specific calendar date.
            - dateType "unknown": set date to null.
            - For lab assignments, use the week of that lab, and note that some may be due the following week. Do not invent due times.

            TASK RULES:
            - Include actionable tasks even when their deadlines are unknown.
            - Do not include ordinary class meetings, lectures, or activities unless the student must complete work for them.
            - Do not create separate tasks for individual steps of one assignment unless the syllabus treats them as separate deliverables.
            - Use the actual task names from the syllabus when available.
            - Do not duplicate tasks.
            - Include useful notes about submission instructions, requirements, or timing when available.
            - Do not invent assignment requirements or occurrences.
            - If the syllabus says a task happens before or after EACH lab, create one separate task for EVERY lab exercise in the schedule, including asynchronous labs and weeks without a "WEEK" number.
            - Go through the schedule one week at a time and do not skip any lab. Skip only weeks marked as having no labs.
            - Name them consistently, such as "Pre-Lab - <exercise name>" and "Lab Assignment - <exercise name>".
            - Never write calendar dates or weekdays for deadlines in notes.
            - A pre-lab is due before the next lab meeting. If it is listed in a week with no labs, use the next week that has a lab.
            - If a date is written in the syllabus (such as an exam date), dateType MUST be "exact" and date MUST contain it as YYYY-MM-DD.
            - For quizzes or other work that repeats weekly in section, return ONE task with dateType "weekly", plus:
            "date": Monday of the first week, "count": total number stated (include any syllabus quiz in this total),
            "skipWeeks": the Monday of every week the syllabus excludes, including weeks with breaks or exams.
            - Never invent numbered homework sets. If homework dates are not given, return one "Homework" task with dateType "unknown".

            PRIORITY:
            Assign an integer from 1 to 5:
            1 = lowest priority
            3 = normal priority
            5 = highest priority
            Consider urgency, grading importance, and task type.
            Use 3 when the syllabus does not provide enough information.

            GENERAL:
            - Every task must contain all five fields.
            - Use null for date only when dateType is unknown.
            - Return an empty array only if there are no actionable tasks.

            STUDENT'S SELECTED SECTION:
            %s

            COURSE SYLLABUS:
            %s

            """.formatted(section, content);

        System.out.println("PROMPT LENGTH: " + promptText.length());

        OpenAiChatOptions options = OpenAiChatOptions.builder()
            .model("openai/gpt-oss-20b")
            .maxTokens(5000)
            .reasoningEffort("low")
            .build();

        Prompt prompt = new Prompt(
            List.of(new UserMessage(promptText)),
            options
        );

        ChatResponse response = chatClient.prompt(prompt).call().chatResponse();

        System.out.println("FULL AI RESPONSE:");
        System.out.println(response);

        System.out.println("AI RESULT:");
        System.out.println(response.getResult());

        System.out.println("AI OUTPUT:");
        System.out.println(response.getResult().getOutput());

        String result = response.getResult().getOutput().getText();

        System.out.println("AI TEXT:");
        System.out.println(result);

            ObjectMapper mapper = new ObjectMapper();
            DayOfWeek day = meetingDay.isBlank() ? null
                : DayOfWeek.valueOf(meetingDay.trim().toUpperCase());
            List<Task> tasks = Arrays.stream(mapper.readValue(result, RawTask[].class))
                    .flatMap(t -> expand(t, day))
                    .toList();
            return ResponseEntity.ok(mapper.writeValueAsString(tasks));

        } catch (Exception e) {
            e.printStackTrace();
            return ResponseEntity.status(500).body("Error processing syllabus");
        }
    }

}